"""FAQ con ~50 preguntas sobre metricas, pruebas estadisticas y el pipeline.
Usa TF-IDF + cosine similarity para encontrar la mejor respuesta."""

from __future__ import annotations

import logging
from typing import Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.i18n import t

log = logging.getLogger(__name__)

FAQ = [
    ("¿Qué es MAE?", "MAE (Mean Absolute Error / Error Absoluto Medio) es el promedio de las diferencias absolutas entre los valores reales y los predichos. Se mide en las mismas unidades que los datos (kg en este caso). Un MAE de 10 kg significa que, en promedio, el modelo se equivoca por 10 kg por dia."),
    ("¿Qué es RMSE?", "RMSE (Root Mean Squared Error) es la raiz cuadrada del promedio de los errores al cuadrado. Penaliza mas los errores grandes que el MAE. Siempre es >= MAE. Un RMSE cercano al MAE indica que no hay errores extremos."),
    ("¿Qué es R²?", "R² (coeficiente de determinacion) mide que fraccion de la variabilidad de los datos explica el modelo. Va de -inf a 1. R²=1 es prediccion perfecta, R²=0 equivale a predecir siempre la media, R²<0 significa que el modelo es peor que la media historica."),
    ("¿Qué es MAPE?", "MAPE (Mean Absolute Percentage Error) expresa el error como porcentaje del valor real. Es util para comunicar resultados a personas no tecnicas. En este dashboard se calcula ignorando dias con menos de 1 kg para evitar divisiones por cero."),
    ("¿Qué es sMAPE?", "sMAPE (Symmetric MAPE) es una version simetrica del MAPE que evita valores extremos cuando los valores reales son cercanos a cero. Usa el promedio de valor real y predicho como denominador, lo que lo hace mas robusto."),
    ("¿Qué es MASE?", "MASE (Mean Absolute Scaled Error) compara el MAE del modelo contra el MAE de un baseline naive estacional (y[t-7]). MASE<1 indica que el modelo supera al baseline naive. Es una metrica independiente de la escala."),
    ("¿Qué es Theil's U?", "Theil's U compara el RMSE del modelo contra el RMSE del baseline naive simple (y[t-1]). U<1 indica que el modelo es mejor que predecir 'manana igual que hoy'. Es un indice relativo, no una metrica absoluta."),
    ("¿Qué es el score compuesto?", "El score compuesto combina R² (40%), MAE (35%) y RMSE (25%) normalizados por min-max entre todos los modelos. Un score de 1.0 es el mejor modelo del conjunto evaluado, y 0.0 el peor."),
    ("¿Qué es ADF?", "ADF (Augmented Dickey-Fuller) prueba si una serie temporal tiene raiz unitaria (no es estacionaria). H0: la serie NO es estacionaria. Si p<0.05, rechazamos H0 y la serie es estacionaria (buena noticia para modelos AR)."),
    ("¿Qué es KPSS?", "KPSS es complementario al ADF. H0: la serie ES estacionaria (al reves que ADF). Si p<0.05, rechazamos H0 y la serie NO es estacionaria. Usamos ambos juntos para un diagnostico robusto."),
    ("¿Qué es Ljung-Box?", "Ljung-Box evalua si los residuos del modelo tienen autocorrelacion (estructura que el modelo no capturo). H0: los residuos son ruido blanco. Si p<0.05, el modelo dejo patrones sin explicar."),
    ("¿Qué es Shapiro-Wilk?", "Shapiro-Wilk evalua si los residuos del modelo siguen una distribucion normal. H0: los residuos son normales. Si p<0.05, no son normales y los intervalos de prediccion parametricos no son confiables."),
    ("¿Qué es Durbin-Watson?", "Durbin-Watson detecta autocorrelacion de primer orden en los residuos. DW~2 indica residuos independientes (OK). DW<1.5 sugiere autocorrelacion positiva; DW>2.5 sugiere autocorrelacion negativa."),
    ("¿Qué es Diebold-Mariano?", "Diebold-Mariano compara si dos modelos tienen precision significativamente diferente. H0: ambos modelos son igual de precisos (mismo MSE). Si p<0.05, la diferencia es estadisticamente significativa."),
    ("¿Qué es walk-forward cross-validation?", "Walk-forward CV respeta el orden temporal de los datos. En cada fold, entrena con datos hasta un punto y evalua en los dias siguientes. A diferencia del CV aleatorio, no mezcla pasado y futuro."),
    ("¿Cuál es la diferencia entre modelos clásicos e híbridos?", "Los modelos clasicos son estadisticos (ARIMA, SARIMA) o de ML puro (Random Forest, Gradient Boosting). Los hibridos combinan ambos paradigmas: el Hibrido Residual usa ARIMA para tendencia y GradientBoosting para residuos; el Hibrido Stacking fusiona MLP y SARIMA con un meta-modelo Ridge."),
    ("¿Por qué son 12 modelos?", "Se evaluan 4 de ML (Ridge, Random Forest, Gradient Boosting, MLP), 6 estadisticos clasicos (Naive, Seasonal Naive, ARIMA, SARIMA, Holt-Winters, STL Forecast) y 2 hibridos (Residual y Stacking). Esta diversidad permite comparar paradigmas distintos sobre el mismo problema."),
    ("¿Qué modelo ganó?", "El modelo ganador se determina por el score compuesto que combina R² (40%), MAE (35%) y RMSE (25%). El ranking se actualiza cada vez que se ejecuta el pipeline."),
    ("¿Qué features usa el modelo?", "Se usan 11 features: dia de la semana, dia del mes, mes, si es fin de semana, lags de 1, 7 y 14 dias, medias moviles de 7 y 14 dias, desviacion estandar movil de 7 dias, y el ratio de actividad de la ultima quincena."),
    ("¿Cómo se interpreta el forecast?", "El pronostico usa 'recursive multi-step forecasting': predice el dia 1, lo anade a la historia, y predice el dia 2, etc. El error se acumula con el horizonte, por eso limitamos el dashboard a 30 dias."),
    ("¿Qué es el dataset?", "El dataset es el Kaggle Store Item Demand Forecasting Challenge. Usamos Store 2, Item 28 (la serie con mayor volumen y menor coeficiente de variacion entre las top 30 por volumen). Tiene 1826 dias sin huecos (2013-2017)."),
    ("¿Qué es Streamlit?", "Streamlit es un framework Python para crear dashboards interactivos de datos sin necesidad de escribir HTML, CSS o JavaScript. Este dashboard esta construido completamente en Streamlit."),
    ("¿Cómo cambio el tema?", "Usa el boton de tema en la barra lateral (🌙/☀️) o ve a la pagina de Configuracion. El tema cambia instantaneamente entre modo claro (paleta verde corporativa) y oscuro."),
    ("¿Cómo cambio el idioma?", "Usa los botones 🇪🇸 ES / 🇬🇧 EN en la barra lateral. Todo el dashboard cambia de idioma al instante."),
    ("¿Dónde descargo los reportes?", "En la pagina '📥 Reportes' encontraras botones para descargar los resultados en PDF, Word y Excel con tablas, graficos y analisis completos."),
    ("¿Qué significan los colores en las tablas?", "El modelo ganador aparece resaltado en verde. Las tablas usan la paleta corporativa verde (#059669). En el grafico de scores, la barra del ganador es verde oscuro y las demas son verde claro."),
    ("¿Puedo usar mis propios datos?", "Actualmente el dashboard esta configurado para el dataset publico de Kaggle. Para usar tus propios datos, necesitarias modificar el archivo de configuracion del pipeline."),
    ("¿Cada cuánto se actualizan los resultados?", "Los resultados del pipeline se cachean por 1 hora. Puedes forzar una actualizacion recargando la pagina."),
    ("¿Qué es SIGECAM?", "SIGECAM (Sistema de Gestion del Camal Municipal) es el proyecto original de tesis del cual se extrajo y adapto el pipeline de forecasting de 12 modelos. El pipeline original fue disenado para pronosticar el volumen diario de beneficio en un camal municipal peruano."),
    ("¿Dónde está el código fuente?", "El codigo fuente del pipeline y dashboard esta en el directorio src/ del proyecto. El nucleo del pipeline (modelos, baselines, hibridos, pruebas estadisticas) fue adaptado directamente de SIGECAM."),
]

_questions = [q for q, _ in FAQ]
_answers = [a for _, a in FAQ]
_vectorizer: Optional[TfidfVectorizer] = None
_tfidf_matrix = None


def _ensure_fitted():
    global _vectorizer, _tfidf_matrix
    if _vectorizer is None:
        _vectorizer = TfidfVectorizer(stop_words=None, ngram_range=(1, 2))
        _tfidf_matrix = _vectorizer.fit_transform(_questions)


def find_best(question: str, threshold: float = 0.3) -> Optional[str]:
    """Busca la pregunta mas similar en la FAQ usando cosine similarity.
    Si el score es menor que threshold, devuelve None (no hay match)."""
    _ensure_fitted()
    q_vec = _vectorizer.transform([question])
    scores = cosine_similarity(q_vec, _tfidf_matrix)[0]
    best_idx = scores.argmax()
    best_score = scores[best_idx]
    log.info("FAQ: best_idx=%d score=%.3f query=%r", best_idx, best_score, question[:80])
    if best_score < threshold:
        return None
    return _answers[best_idx]
