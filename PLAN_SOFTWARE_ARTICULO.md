# PLAN DE IMPLEMENTACIÓN — Software Standalone de Validación de Forecasting

**Fecha:** 2026-07-15
**Basado en:** ANALISIS_SIGECAM.md
**Ubicación:** `softwareArticulo/`
**Dataset:** Kaggle "Store Item Demand Forecasting Challenge" — Store 2, Item 28

---

## 1. ARQUITECTURA PROPUESTA

### 1.1 Stack Tecnológico

| Capa | Tecnología | Versión | Justificación |
|---|---|---|---|
| **Lenguaje** | Python | ≥ 3.12 | Igual que SIGECAM |
| **Dashboard** | **Streamlit** | ≥ 1.45 | Ya probado en SIGECAM. Soporta theming custom, chat nativo (`st.chat_message`), audio input (`st.audio_input`). Solo 1 archivo, sin frontend JS separado. |
| **ML / Estadística** | scikit-learn, statsmodels, scipy, pandas, numpy | Mismas versiones que SIGECAM | Reutilización directa del pipeline |
| **Theming** | Streamlit `config.toml` + CSS custom via `st.markdown` | — | Soporta dark/light toggle runtime + paleta propia |
| **i18n** | `gettext` (Python stdlib) + `.po/.mo` | — | Estándar, soportado por Babel, sin dependencias externas |
| **Speech-to-Text** | `speech_recognition` + `vosk` (offline fallback) | 3.10+ | Ligero, soporta offline con Vosk, online con Google Speech |
| **Voz offline** | `vosk` (modelo pequeño español + inglés) | 0.3.45 | ~50 MB por idioma, sin internet |
| **Reportes PDF** | ReportLab | 4.2.5 | Igual que SIGECAM |
| **Reportes Excel** | openpyxl | 3.1.5 | Igual que SIGECAM |
| **Reportes Word** | python-docx | 1.1.2 | Ya usado en scripts/reportes_ml.py |
| **EDA** | matplotlib + seaborn | — | Ya usado en scripts/eda.py |
| **Chat AI** | google-genai (Gemini Flash) | 2.5.0 | Opcional, igual que SIGECAM. Con fallback a respuestas predefinidas si no hay API key |
| **Testing** | pytest, pytest-cov | — | Igual que SIGECAM |

### 1.2 Justificación: ¿Por qué Streamlit y no otra cosa?

| Alternativa | Pros | Contras | Veredicto |
|---|---|---|---|
| **Streamlit** | Ya probado en SIGECAM. Chat nativo. Theming vía config.toml + CSS. `st.audio_input` para STT. Comunidad grande. Despliegue trivial (`streamlit run`). | Dark/light toggle en runtime requiere hack CSS. No es SPA. Menos control granular de layout que Dash. | **ELECCIÓN**. Inercia positiva de SIGECAM, curva de aprendizaje ya pagada, features nuevas (chat, audio) cubren requisitos. |
| Dash (Plotly) | Control total sobre HTML/CSS/JS. Callbacks complejos. Theming real con CSS variables. | Más boilerplate. Requiere conocimiento de React/JS para custom components. Sin chat nativo. | Descartado. Overkill para este alcance. |
| Gradio | Chat nativo excelente. Audio input nativo. HuggingFace themes. | Orientado a demos de modelos, no a dashboards multi-página. Theming limitado. | Descartado. No apto para dashboards con múltiples secciones. |
| Panel (Holoviz) | Muy flexible. Theming con Design. Bokeh/Matplotlib/Plotly. | Curva de aprendizaje alta. Comunidad más pequeña. | Descartado. No justifica el costo de aprendizaje. |
| NiceGUI | UI tipo desktop en navegador. Theming con Quasar. | Framework joven. Menos madurez. Sin ecosistema de componentes. | Descartado por inmadurez. |

### 1.3 Estructura de Carpetas

```
softwareArticulo/
├── README.md
├── requirements.txt
├── pyproject.toml
├── Makefile                          # Comandos: run, test, lint, i18n-extract, i18n-compile
├── .streamlit/
│   └── config.toml                   # Theme base (colores, fuente, dark/light default)
│
├── data/
│   └── dataset_publico.csv           # Columnas: fecha, kg (1826 filas, 2013-2017)
│
├── src/
│   ├── __init__.py
│   │
│   ├── config.py                     # Settings centralizados (paths, constante de pipeline, i18n)
│   │
│   ├── pipeline/                     # ⬅️ NÚCLEO REUTILIZADO DE SIGECAM
│   │   ├── __init__.py
│   │   ├── dataset.py                # ADAPTADO: lee CSV, misma lógica de features
│   │   ├── modelos.py                # COPIADO TAL CUAL de app/services/ml/modelos.py
│   │   ├── baselines.py              # COPIADO TAL CUAL de app/services/ml/baselines.py
│   │   ├── hibridos.py               # COPIADO TAL CUAL de app/services/ml/hibridos.py
│   │   ├── orquestador.py            # ADAPTADO: firma sin Session, recibe arrays
│   │   ├── validacion.py             # ADAPTADO: firma sin Session, recibe arrays
│   │   ├── tuning.py                 # COPIADO TAL CUAL de app/services/ml/tuning.py
│   │   ├── pruebas_estadisticas.py   # COPIADO TAL CUAL
│   │   └── persistencia.py           # COPIADO TAL CUAL
│   │
│   ├── dashboard/                    # ⬅️ UI (Streamlit)
│   │   ├── __init__.py
│   │   ├── app.py                    # Entry point + navegación (sidebar, páginas)
│   │   ├── pages/
│   │   │   ├── __init__.py
│   │   │   ├── home.py               # Resumen ejecutivo: ganador, métricas clave
│   │   │   ├── comparativa.py        # Tabla comparativa 12 modelos + gráfico scores
│   │   │   ├── forecast.py           # Pronóstico interactivo (selector horizonte)
│   │   │   ├── validacion.py         # CV configurable + pruebas estadísticas
│   │   │   ├── eda.py                # Figuras EDA embebidas
│   │   │   ├── reportes.py           # Descarga PDF/Word/Excel
│   │   │   └── settings.py           # Config: tema (claro/oscuro), idioma, colores
│   │   ├── components/
│   │   │   ├── __init__.py
│   │   │   ├── sidebar.py            # Barra lateral: nav, tema, idioma, chat toggle
│   │   │   ├── chat.py               # Chat de ayuda contextual (texto + voz)
│   │   │   ├── theme.py              # Inyección CSS para dark/light + paleta
│   │   │   └── charts.py             # Helpers de gráficos (estilo unificado)
│   │   └── assets/
│   │       ├── logo.png
│   │       └── favicon.ico
│   │
│   ├── i18n/                         # ⬅️ INTERNACIONALIZACIÓN
│   │   ├── __init__.py               # API pública: t("key", lang), set_lang()
│   │   ├── locales/
│   │   │   ├── es/
│   │   │   │   └── LC_MESSAGES/
│   │   │   │       ├── messages.po   # Traducciones español (base)
│   │   │   │       └── messages.mo   # Compilado
│   │   │   └── en/
│   │   │       └── LC_MESSAGES/
│   │   │           ├── messages.po   # Traducciones inglés
│   │   │           └── messages.mo   # Compilado
│   │   └── extract.py               # Script para extraer strings a .po
│   │
│   ├── chat/                         # ⬅️ CHAT DE AYUDA
│   │   ├── __init__.py
│   │   ├── engine.py                 # Orquestador: decide si responde con AI o FAQ
│   │   ├── ai_provider.py            # Gemini Flash (opcional, requiere API key)
│   │   ├── faq.py                    # Respuestas predefinidas (métricas, uso, pipeline)
│   │   ├── context.py                # Construye contexto a partir del estado actual del dashboard
│   │   └── stt.py                    # Speech-to-text (Google Speech / Vosk offline)
│   │
│   ├── reports/                      # ⬅️ GENERACIÓN DE REPORTES
│   │   ├── __init__.py
│   │   ├── excel.py                  # Adaptado de scripts/reportes_ml.py (generar_excel)
│   │   ├── pdf.py                    # Adaptado de scripts/reportes_ml.py (generar_pdf)
│   │   └── word.py                   # Adaptado de scripts/reportes_ml.py (generar_docx)
│   │
│   └── utils/
│       ├── __init__.py
│       ├── cache.py                  # Cache en memoria con TTL (de SIGECAM orquestador)
│       └── logging_config.py         # Configuración de logging
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                   # Fixtures: CSV sintético, dataset cargado
│   ├── test_dataset.py
│   ├── test_modelos.py
│   ├── test_baselines.py
│   ├── test_hibridos.py
│   ├── test_pruebas_estadisticas.py
│   ├── test_orquestador.py
│   ├── test_validacion.py
│   ├── test_i18n.py
│   ├── test_chat.py
│   └── test_reportes.py
│
├── reports_output/                   # Directorio de salida (generado, en .gitignore)
│   ├── eda/                          # Figuras EDA generadas
│   ├── resultados.xlsx
│   ├── resultados.pdf
│   └── resultados.docx
│
└── models/                           # Modelos serializados (generado, en .gitignore)
    ├── best_model.pkl
    └── best_model_meta.json
```

### 1.4 Separación de Responsabilidades

```
┌──────────────────────────────────────────────────────────────┐
│  dashboard/ (Streamlit UI)                                    │
│  - Páginas, sidebar, componentes visuales                     │
│  - NO contiene lógica de negocio                              │
│  - Consume pipeline/ e i18n/                                  │
├──────────────────────────────────────────────────────────────┤
│  pipeline/ (LÓGICA PURA)                                      │
│  - dataset, modelos, baselines, hibridos, tuning, validación  │
│  - CERO dependencias de Streamlit o UI                        │
│  - Solo depende de sklearn, statsmodels, scipy, numpy, pandas │
├──────────────────────────────────────────────────────────────┤
│  i18n/ (Internacionalización)                                 │
│  - Traducciones en .po/.mo                                    │
│  - API: t("clave", lang) -> texto                             │
│  - CERO dependencias de pipeline o dashboard                  │
├──────────────────────────────────────────────────────────────┤
│  chat/ (Ayuda contextual)                                     │
│  - STT (speech-to-text)                                       │
│  - FAQ predefinida + AI opcional                              │
│  - Conoce el estado del dashboard para contextualizar         │
├──────────────────────────────────────────────────────────────┤
│  reports/ (Exportación)                                       │
│  - Genera PDF, Excel, Word desde resultados del pipeline      │
│  - Usa ReportLab, openpyxl, python-docx                       │
└──────────────────────────────────────────────────────────────┘
```

---

## 2. LISTA DE DEPENDENCIAS NUEVAS

### 2.1 Nuevas vs SIGECAM

| Librería | Versión sugerida | Propósito | ¿Estaba en SIGECAM? |
|---|---|---|---|
| `streamlit>=1.45,<2` | 1.45+ | Dashboard interactivo con chat nativo | Sí (solo en requirements-streamlit.txt) |
| `streamlit-option-menu` | 0.4+ | Sidebar con íconos y submenús | No |
| `Babel` | 2.16+ | Extracción y compilación de .po para i18n | No |
| `speechrecognition` | 3.10+ | Speech-to-text online (Google Web Speech API, gratis) | No |
| `vosk` | 0.3.45 | Speech-to-text OFFLINE (modelos español + inglés) | No |
| `pyaudio` | 0.2.14 | Captura de micrófono para vosk/speechrecognition | No |
| `python-docx` | 1.1.2 | Reportes Word (ya usado en scripts/reportes_ml.py pero no pineado) | No (implícito) |
| `matplotlib` | 3.9+ | Figuras EDA | No (implícito en scripts/eda.py) |
| `seaborn` | 0.13+ | Estilo de figuras EDA | No (implícito en scripts/eda.py) |
| `plotly` | 5.22+ | Gráficos interactivos en Streamlit (alternativa a matplotlib inline) | No |
| `kaleido` | 0.2.1 | Exportar plotly a PNG para PDF/Word | No |

### 2.2 Reutilizadas de SIGECAM (mismas versiones)

| Librería | Versión | Propósito |
|---|---|---|
| `scikit-learn` | 1.5.2 | 4 modelos ML + CV + StackingRegressor |
| `statsmodels` | 0.14.4 | ARIMA, SARIMA, Holt-Winters, STL, ADF, KPSS, Ljung-Box, Durbin-Watson |
| `scipy` | ≥ 1.11, < 1.15 | Shapiro-Wilk, Diebold-Mariano |
| `pandas` | 2.2.3 | Feature engineering |
| `numpy` | ≥ 1.26, < 3 | Operaciones numéricas |
| `prophet` | 1.1.6 | Prophet (opcional) |
| `joblib` | (sklearn) | Persistencia de modelos |
| `reportlab` | 4.2.5 | PDF |
| `openpyxl` | 3.1.5 | Excel |
| `google-genai` | 2.5.0 | Chat con IA (opcional) |
| `pytest` | 8.3.4 | Testing |

### 2.3 requirements.txt propuesto

```
# ── Dashboard ──
streamlit>=1.45,<2
streamlit-option-menu>=0.4,<1

# ── Pipeline ML (desde SIGECAM) ──
scikit-learn==1.5.2
statsmodels==0.14.4
scipy>=1.11,<1.15
pandas==2.2.3
numpy>=1.26,<3
prophet==1.1.6  ; python_version >= "3.10"

# ── i18n ──
Babel>=2.16,<3

# ── Speech-to-Text ──
SpeechRecognition>=3.10,<4
vosk>=0.3.45,<1
pyaudio>=0.2.14,<1

# ── Reportes ──
reportlab==4.2.5
openpyxl==3.1.5
python-docx>=1.1.2,<2

# ── Gráficos ──
matplotlib>=3.9,<4
seaborn>=0.13,<1
plotly>=5.22,<6
kaleido==0.2.1

# ── IA (opcional) ──
google-genai==2.5.0

# ── Utilidades ──
python-dotenv>=1.0.1,<2

# ── Dev / Test ──
pytest>=8.3,<9
pytest-cov>=6,<7
ruff>=0.8,<1
```

---

## 3. PLAN DE MIGRACIÓN: QUÉ SE COPIA, ADAPTA O DESCARTA

### 3.1 COPIAR TAL CUAL (sin cambios de código)

| Origen (SIGECAM) | Destino (softwareArticulo) | Líneas | Justificación |
|---|---|---|---|
| `app/services/ml/modelos.py` | `src/pipeline/modelos.py` | 243 | 4 modelos ML + métricas. Solo depende de sklearn + numpy. CERO dependencias del camal. |
| `app/services/ml/baselines.py` | `src/pipeline/baselines.py` | 353 | 6-7 baselines estadísticos. Depende de statsmodels + numpy. CERO dependencias del camal. |
| `app/services/ml/hibridos.py` | `src/pipeline/hibridos.py` | 324 | 2 híbridos (Residual, Stacking). Depende de statsmodels + sklearn. CERO dependencias del camal. |
| `app/services/ml/pruebas_estadisticas.py` | `src/pipeline/pruebas_estadisticas.py` | 348 | Tests estadísticos + métricas extra. CERO dependencias del camal. |
| `app/services/ml/tuning.py` | `src/pipeline/tuning.py` | 189 | RandomizedSearchCV. Solo sklearn. CERO dependencias del camal. |
| `app/services/ml/persistencia.py` | `src/pipeline/persistencia.py` | 135 | Serialización joblib. Solo sklearn + numpy. CERO dependencias del camal. |

**Total copiado:** ~1,592 líneas (6 archivos)

### 3.2 ADAPTAR (cambios mínimos en firma o fuente de datos)

| Origen (SIGECAM) | Destino (softwareArticulo) | Líneas orig. | Cambios necesarios |
|---|---|---|---|
| `app/services/ml/dataset.py` | `src/pipeline/dataset.py` | 231 | **Reescribir `_kg_diarios_desde_bd()`**: leer `data/dataset_publico.csv` en vez de consultar `Carcasa`. La función `_rellenar_dias()` se simplifica (el dataset ya no tiene huecos). `_agregar_features()` y `construir_fila_forecast()` se mantienen IGUAL. Las constantes (FEATURES, LAG_*, MIN_DIAS_HISTORICOS) se mantienen. |
| `app/services/ml/orquestador.py` | `src/pipeline/orquestador.py` | 247 | **Cambiar firma de `generar_comparativa()`**: recibir arrays (X_train, y_train, X_test, y_test, df_full, fechas_test) en vez de `Session`. Eliminar `from sqlmodel import Session`. El resto del código (entrenar_todos, _forecast_multi_step, _construir_diagnostico) queda IGUAL. Eliminar cache de producción (no necesario sin BD). |
| `app/services/ml/validacion.py` | `src/pipeline/validacion.py` | 346 | **Cambiar firma de `generar_validacion()`**: recibir arrays en vez de `Session`. Incluir explícitamente los híbridos en el ranking unificado (ya lo hace, pero verificar). Simplificar cache. |
| `scripts/reportes_ml.py` | `src/reports/excel.py`, `pdf.py`, `word.py` | 365 | **Separar en 3 archivos** (un formato por archivo). **Cambiar paths de salida** a `reports_output/`. Agregar i18n a títulos y leyendas. La estructura de datos de entrada (dict de ranking, CV, tests) es IDÉNTICA. |
| `scripts/eda.py` | `src/dashboard/pages/eda.py` | 208 | **Integrar como página de Streamlit** (no script standalone). **Leer del dataset público** (CSV). Las funciones de generación de figuras se mantienen igual. Agregar i18n a títulos. |
| `dashboard_streamlit.py` | `src/dashboard/app.py` + `pages/*.py` + `components/*.py` | 317 | **Refactorización completa** en múltiples archivos (separación de concerns). **Eliminar login** (no necesario). **Agregar theming, i18n, chat**. La lógica de carga de datos y visualización de métricas se preserva. |

**Total adaptado:** ~1,714 líneas (6 módulos de origen → ~12 archivos destino)

### 3.3 DESCARTAR (específico del camal municipal)

| Origen (SIGECAM) | Razón para descartar |
|---|---|
| `app/main.py`, `app/config.py`, `app/database.py` | FastAPI app del camal. No necesaria para standalone. |
| `app/models/*` (14 archivos) | Entidades del negocio (Comerciante, LoteIngreso, etc.). Irrelevantes. |
| `app/routers/*` (10 archivos) | Endpoints HTTP del sistema de gestión del camal. |
| `app/services/pesaje.py`, `liquidacion.py`, `lote.py`, `inspeccion.py`, `tarifa.py`, `reportes.py`, `permisos.py`, `security.py`, `sunat.py`, `codigos_sunat.py`, `csit.py`, `pase_salida.py`, `especie.py`, `comerciante_import.py`, `reglas_tarifa.py` | Lógica de negocio del camal. |
| `app/services/ai/` (4 archivos) | Análisis ejecutivo del dashboard del camal. Se reemplaza por `src/chat/ai_provider.py` (ayuda contextual). |
| `app/services/facturacion/` (5 archivos) | Facturación SUNAT Perú. Irrelevante. |
| `app/services/templates.py` | Envuelve Jinja2Templates de FastAPI. No necesario. |
| `app/services/i18n.py` | i18n muy básico (solo cambia idioma en cookie). Se reemplaza por `src/i18n/` completo con gettext. |
| `app/templates/*` (16 archivos) | HTML server-rendered del camal. Se reemplaza por Streamlit. |
| `app/static/*` | CSS y JS del camal. |
| `app/utils/backup.py`, `reports.py`, `scheduler.py` | Backups de BD, recibos PDF, scheduler de respaldos del camal. |
| `alembic/` (14 migraciones) | Migraciones del schema del camal. |
| `scripts/create_admin.py`, `seed_*.py`, `cargar_tarifas_2021.py`, `install_*.ps1`, etc. | Scripts operativos del camal y despliegue Windows. |
| `tests/test_liquidacion*.py`, `test_pesaje*.py`, `test_lote*.py`, etc. | Tests de la lógica de negocio del camal. |
| `data/camal.db`, `data/backups/` | BD del camal. |
| `.env.example`, `.env` | Variables específicas del camal (SUNAT, backup_hour, etc.). |
| `docker-compose.yml`, `Dockerfile*` | Despliegue del camal. Se puede recrear un Dockerfile simple para el artículo. |

**Total descartado:** ~5,800+ líneas (el 72% del proyecto SIGECAM)

---

## 4. ROADMAP POR FASES

### Fase 1: Pipeline + Dataset Público (Semana 1-2)

**Objetivo:** Que los 12 modelos entrenen y rankeen sobre el dataset público de retail.

**Tareas:**
1. Crear estructura de carpetas (`data/`, `src/pipeline/`, `tests/`).
2. Copiar tal cual los 6 archivos del pipeline (`modelos.py`, `baselines.py`, `hibridos.py`, `pruebas_estadisticas.py`, `tuning.py`, `persistencia.py`).
3. Adaptar `dataset.py`: reescribir `_kg_diarios_desde_bd()` para leer `data/dataset_publico.csv`. Simplificar `_rellenar_dias()` (el dataset ya es continuo, sin huecos). Mantener `_agregar_features()` y `construir_fila_forecast()` sin cambios.
4. Adaptar `orquestador.py`: cambiar firma para recibir arrays, no `Session`. Probar `generar_comparativa()` con el dataset público.
5. Adaptar `validacion.py`: cambiar firma para recibir arrays. Probar `generar_validacion()`.
6. Verificar que el ranking unificado incluya los 12 modelos (4 ML + 6 estadísticos + 2 híbridos).
7. **Documentar la estacionalidad anual** presente en el dataset público pero ausente en el del camal: evaluar si SARIMA con m=365 o agregar feature `month` ya captura este efecto, o documentarlo como limitación del pipeline original al dominio sin estacionalidad anual fuerte.
8. Escribir tests unitarios para dataset, orquestador y validacion adaptados.
9. Ejecutar `scripts/eda.py` adaptado para generar las figuras exploratorias.

**Entregable:** Script `python -m src.pipeline.orquestador` que imprime ranking unificado de 12 modelos en consola.

---

### Fase 2: Dashboard Base + Theming (Semana 3-4)

**Objetivo:** Dashboard Streamlit funcional con modo claro/oscuro y paleta de colores propia.

**Tareas:**
1. Crear `src/dashboard/app.py` con configuración de página y navegación por sidebar.
2. Configurar `.streamlit/config.toml` con:
   - Tema base (colores primario/secundario de la paleta SIGECAM: verde #059669).
   - Fuente personalizada.
   - Logo y favicon.
3. Implementar `src/dashboard/components/theme.py`:
   - Inyectar CSS custom vía `st.markdown` para variables de color.
   - Componente toggle claro/oscuro en sidebar (usa `st.session_state.theme`).
   - CSS variables para: `--bg-primary`, `--bg-secondary`, `--text-primary`, `--accent`, etc.
4. Implementar `src/dashboard/components/sidebar.py`:
   - Navegación entre páginas (home, comparativa, forecast, validación, eda, reportes, settings).
   - Toggle de tema.
   - Selector de idioma (placeholder, funcional en Fase 3).
5. Implementar `src/dashboard/pages/home.py`:
   - Métricas del modelo ganador (cards).
   - Mini-tabla top 5 del ranking.
   - Gráfico de forecast 7 días.
6. Implementar `src/dashboard/pages/comparativa.py`:
   - Tabla comparativa de 12 modelos (adaptada de `dashboard_streamlit.py:_render_tabla_ranking`).
   - Gráfico de barras de scores (top 8).
   - Gráfico radar/spider de métricas (MAE, RMSE, R², MAPE) para top 3.
7. Implementar `src/dashboard/pages/forecast.py`:
   - Gráfico interactivo de pronóstico con selector de horizonte (7/14/30 días).
   - Serie histórica + forecast superpuestos.
   - Bandas de confianza (si se implementan, opcional).
8. Asegurar que todos los charts usen la paleta de colores del tema activo.

**Entregable:** `streamlit run src/dashboard/app.py` — dashboard navegable con tema claro/oscuro.

---

### Fase 3: Internacionalización (i18n) (Semana 5)

**Objetivo:** Interfaz completamente bilingüe (español/inglés) sin textos hardcodeados.

**Tareas:**
1. Instalar y configurar Babel (`babel.cfg` o extracción manual).
2. Crear archivos `.pot` / `.po` para español (base) e inglés:
   - `src/i18n/locales/es/LC_MESSAGES/messages.po`
   - `src/i18n/locales/en/LC_MESSAGES/messages.po`
3. Compilar a `.mo` (comando `pybabel compile` o script).
4. Implementar `src/i18n/__init__.py`:
   - `t(key, lang=None)` → busca traducción, fallback a clave.
   - `set_lang(lang)` → guarda en `st.session_state.lang`.
   - `get_lang()` → lectura con fallback a navegador o 'es'.
   - Usar `gettext.translation` internamente.
5. Agregar selector de idioma en sidebar (ES / EN toggle).
6. Reemplazar TODOS los strings hardcodeados en el dashboard por llamadas a `t("key")`.
7. Strings a traducir (~150-200 claves):
   - Navegación: "Dashboard", "Model Comparison", "Forecast", etc.
   - Métricas: "MAE (kg)", "RMSE (kg)", "R² Score", etc.
   - Tablas: encabezados de columnas.
   - Interpretaciones: texto de diagnóstico del modelo ganador.
   - Botones: "Download PDF", "Run Cross-Validation", etc.
   - Chat: mensajes del sistema, sugerencias.
8. Añadir tests de cobertura i18n: verificar que todas las claves existen en ambos idiomas.
9. **NOTA:** Las traducciones del diagnóstico ejecutivo (`_construir_diagnostico`) deben manejarse como strings parametrizados tipo `t("diagnostic.r2_excellent", r2=0.87)`.

**Entregable:** Dashboard cambia dinámicamente de idioma; cero strings en español hardcodeados en código.

---

### Fase 4: Chat de Ayuda Contextual (Semana 6-7)

**Objetivo:** Chatbot que responde dudas sobre métricas, uso del dashboard y pipeline.

**Tareas:**
1. Implementar `src/chat/faq.py` con respuestas predefinidas (~50 preguntas):
   - ¿Qué es MAE/RMSE/R²/MAPE/sMAPE/MASE/Theil's U?
   - ¿Cómo se interpreta el score compuesto?
   - ¿Qué significan las pruebas ADF/KPSS/Ljung-Box/Shapiro-Wilk/Diebold-Mariano?
   - ¿Qué es walk-forward cross-validation?
   - ¿Cuál es la diferencia entre los modelos clásicos y los híbridos?
   - ¿Por qué 12 modelos y no más/menos?
   - ¿Qué features usa el modelo?
   - Etc.
   - Usar pattern matching simple (TF-IDF + cosine similarity o fuzzywuzzy).
2. Implementar `src/chat/context.py`:
   - Construir prompt con el estado actual (ganador, métricas, dataset info).
   - Inyectar contexto en respuestas de FAQ ("hablando de tu dataset de 1826 días...").
3. Implementar `src/chat/ai_provider.py`:
   - Gemini Flash como fallback para preguntas no cubiertas por FAQ.
   - Si no hay API key, responder amablemente que la IA no está configurada.
   - Prompt engineering: sistema de ayuda contextual, solo responde sobre el pipeline, no se sale del dominio.
4. Implementar `src/chat/stt.py`:
   - **Online (prioritario):** `speech_recognition` con Google Web Speech API (gratis, sin key, latencia ~1-2s).
   - **Offline (fallback):** `vosk` con modelo pequeño español (vosk-model-small-es-0.42, ~40 MB) + inglés (vosk-model-small-en-us-0.15, ~40 MB).
   - Detectar idioma del audio para activar el modelo correcto.
   - Indicador visual de "escuchando..." en el chat.
5. Implementar `src/chat/engine.py`:
   - Orquestador: recibe query (texto o transcripción de audio), busca en FAQ. Si no coincide, escala a Gemini (si está configurado).
   - Rate limiting simple (evitar abuso de la API de Gemini).
6. Implementar `src/dashboard/components/chat.py`:
   - Botón flotante (FAB) o panel lateral derecho deslizable con `st.chat_message`.
   - Entrada de texto (`st.chat_input`) Y botón de micrófono (`st.audio_input` → STT).
   - Historial de conversación en `st.session_state`.
   - Mensajes predefinidos de sugerencia como chips cliqueables.
7. Integrar el chat en todas las páginas del dashboard (componente persistente en sidebar o floating).

**Entregable:** Chat funcional con voz y texto que responde correctamente a ≥80% de preguntas típicas sobre el dashboard.

---

### Fase 5: Reportes Exportables (Semana 8)

**Objetivo:** Descarga de resultados en PDF, Word y Excel con diseño profesional.

**Tareas:**
1. Adaptar `scripts/reportes_ml.py` a 3 archivos separados:
   - `src/reports/excel.py` — 4 hojas (Tabla Comparativa, CV, Hiperparámetros, Pruebas Estadísticas).
   - `src/reports/word.py` — Documento formateado con tabla, interpretación, CV, pruebas, conclusión.
   - `src/reports/pdf.py` — Igual que Word pero en PDF con ReportLab (A4 landscape).
2. Agregar a cada reporte:
   - **Portada** con título, fecha, dataset info, número de modelos.
   - **Tabla comparativa** con las 12 filas + columnas de métricas (estilizada con colores de la paleta).
   - **Gráficos embebidos**:
     - PDF/Word: insertar imágenes PNG de los gráficos de scores, forecast, CV (exportados con `kaleido` desde plotly).
     - Excel: mini-gráficos con sparklines o chart objects de openpyxl (opcional, más complejo).
   - **i18n**: títulos y leyendas en el idioma activo al momento de la descarga.
3. Implementar `src/dashboard/pages/reportes.py`:
   - Botones de descarga: "Download Excel", "Download PDF", "Download Word".
   - Selector de formato con preview de qué incluye cada uno.
   - Barra de progreso durante la generación (puede tomar 3-8s con gráficos).
4. Agregar metadatos al PDF/Word: autor, keywords, fecha de generación.
5. Asegurar que las figuras EDA también se incluyan en los reportes PDF/Word (sección de apéndice).

**Entregable:** Botón de descarga genera reporte completo en <10 segundos con tablas, gráficos y texto en el idioma activo.

---

### Fase 6: Pulido, Tests y Documentación (Semana 9-10)

**Objetivo:** Software listo para artículo científico.

**Tareas:**
1. Cobertura de tests ≥ 80% en `src/pipeline/`.
2. Tests de integración: end-to-end con `data/dataset_publico.csv`.
3. `README.md` completo:
   - Instalación (`pip install -r requirements.txt`).
   - Ejecución (`streamlit run src/dashboard/app.py`).
   - Estructura del proyecto.
   - Cómo reproducir los resultados del artículo.
4. `Makefile` con comandos:
   - `make run` — streamlit run.
   - `make test` — pytest con coverage.
   - `make lint` — ruff check.
   - `make i18n-extract` — extraer strings a .pot.
   - `make i18n-compile` — compilar .po a .mo.
   - `make clean` — limpiar outputs.
5. Fijar seed global (`random_state=42` en sklearn, `np.random.seed(42)`) para resultados reproducibles.
6. Archivo `reproducibility.md` documentando:
   - Cómo se seleccionó la serie (Store 2, Item 28).
   - Preprocesamiento aplicado.
   - Hiperparámetros exactos de cada modelo.
   - Semillas aleatorias usadas.
   - Instrucciones para replicar con otro subconjunto del dataset.

**Entregable:** Proyecto limpio, documentado y testedo.

---

## 5. RIESGOS TÉCNICOS

### 5.1 Riesgos Altos

| Riesgo | Impacto | Mitigación |
|---|---|---|
| **Estacionalidad anual en dataset público** (presente, ausente en camal) | El pipeline original de SIGECAM asume estacionalidad semanal (period=7). La estacionalidad anual (m=365) no está modelada. SARIMA(1,1,1)×(1,0,1,7) puede no capturar patrones anuales. | Evaluar dos variantes del experimento: (a) pipeline original sin cambios como baseline, (b) pipeline con `month` como feature adicional (ya existe) + SARIMA con seasonal_order ampliado. Documentar en el artículo como limitación o extensión. |
| **Latencia de speech-to-text** (online) | Google Speech API puede tardar 2-5s en transcripciones largas. El usuario puede frustrarse. | Mostrar indicador visual de "escuchando/procesando". Limitar grabación a 10s máx. Proveer fallback offline inmediato con Vosk. |
| **Streamlit dark/light toggle en runtime** | Streamlit no soporta nativamente cambio de tema en caliente. El hack de inyectar CSS puede ser frágil entre versiones. | Usar `st.markdown` con `<style>` dinámico basado en `st.session_state.theme`. Definir todas las variables de color en un solo bloque CSS intercambiable. Probar en CI con distintas versiones de Streamlit. |

### 5.2 Riesgos Moderados

| Riesgo | Impacto | Mitigación |
|---|---|---|
| **Vosk modelos offline pesados** (~40 MB c/u × 2 idiomas = 80 MB) | Tamaño del repo o tiempo de descarga inicial. | No incluir modelos en git. Script de descarga automática (`python -m src.chat.stt --download-models`). Documentar en README. |
| **Consistencia de métricas entre dataset público y tesis** | Si los resultados en el dataset público contradicen los de la tesis (ej. GradientBoosting gana aquí pero MLP ganaba en el camal), puede debilitar la narrativa científica. | Enmarcar el artículo como "validación cruzada de dominio": el pipeline es robusto metodológicamente, los resultados varían por dominio (esperado). No comparar métricas absolutas, comparar rankings y consistencia de pruebas estadísticas. |
| **python-docx no genera Word con gráficos embebidos** (limitación de la librería) | Los gráficos en Word serían imágenes PNG insertadas, no gráficos nativos editables. | Aceptable para el alcance. Documentar como "gráficos estáticos de alta resolución". Si se requiere nativo, evaluar `python-pptx` o `XlsxWriter` con chart objects. |
| **Prophet no disponible sin cmdstan** | Prophet se omite del ranking si cmdstan no está instalado. En Linux/macOS es trivial, en Windows requiere compilador C++. | Ofrecer instrucciones de instalación para los 3 SO en README. Si no está disponible, correr con 11 modelos y documentar. |

### 5.3 Riesgos Bajos

| Riesgo | Impacto | Mitigación |
|---|---|---|
| `streamlit-option-menu` no mantenido activamente | Podría romper con futuras versiones de Streamlit. | Es un componente popular (800+ estrellas). Si falla, reemplazar con `st.selectbox` + `st.radio` nativos. |
| API de Gemini cambia (google-genai) | El chat de ayuda contextual se degrada a solo FAQ. | El FAQ es completamente offline. Gemini es opcional. Si la API cambia, actualizar el adapter en `ai_provider.py`. |
| Dependencias pesadas de `matplotlib` (~15 MB) | Tiempo de instalación en CI. | Solo se usa para EDA (no en el dashboard runtime). Separar `requirements.txt` de `requirements-eda.txt`. |

---

## 6. DECISIONES DE DISEÑO CLAVE

### 6.1 Theming: CSS Variables + Streamlit config.toml

```
.streamlit/config.toml:
[theme]
base="light"
primaryColor="#059669"       # Verde SIGECAM
backgroundColor="#FFFFFF"
secondaryBackground="#F0FDF4" # Verde muy claro
textColor="#1F2937"
font="sans serif"

Runtime toggle (theme.py):
st.session_state.theme ∈ {"light", "dark"}
→ Inyecta bloque <style> con variables CSS opuestas
→ st.markdown(style, unsafe_allow_html=True)
```

### 6.2 i18n: Gettext + Babel

```python
# src/i18n/__init__.py
import gettext
from pathlib import Path

_LOCALES = Path(__file__).parent / "locales"

def t(key: str, lang: str | None = None, **kwargs) -> str:
    lang = lang or _current_lang()
    try:
        t = gettext.translation("messages", _LOCALES, languages=[lang])
        text = t.gettext(key)
    except FileNotFoundError:
        text = key  # fallback: mostrar clave cruda
    return text.format(**kwargs) if kwargs else text
```

Uso en código: `t("metrics.mae")` → "Error Absoluto Medio (MAE)" / "Mean Absolute Error (MAE)"

### 6.3 Chat: FAQ + Gemini con fallback en cascada

```
Usuario pregunta → 
  1. FAQ (TF-IDF + cosine similarity, threshold 0.6)
     → ¿match? → Respuesta predefinida con contexto del dashboard
  2. Gemini Flash (si GEMINI_API_KEY configurada)
     → Prompt con system: "Eres un asistente especializado en forecasting..."
     → Rate limit: 10 preguntas/minuto
  3. Fallback: "Lo siento, no puedo responder eso. Prueba a preguntar sobre..."
```

### 6.4 Speech-to-Text: Google Speech (online) + Vosk (offline)

```python
# src/chat/stt.py
def transcribe(audio_bytes: bytes, lang: str = "es") -> str:
    # 1. Intentar Google Speech (requiere internet)
    try:
        import speech_recognition as sr
        r = sr.Recognizer()
        with sr.AudioFile(audio_bytes) as source:
            audio = r.record(source)
        return r.recognize_google(audio, language="es-ES" if lang == "es" else "en-US")
    except (sr.UnknownValueError, sr.RequestError):
        pass
    
    # 2. Fallback a Vosk (offline)
    import vosk
    model = _get_vosk_model(lang)  # descarga automática si no existe
    rec = vosk.KaldiRecognizer(model, 16000)
    rec.AcceptWaveform(audio_bytes)
    return json.loads(rec.FinalResult()).get("text", "")
```

### 6.5 Pipeline: Refactorización de firmas

La dependencia clave a romper es `Session` de SQLModel. Estrategia:

```python
# ANTES (SIGECAM):
def generar_comparativa(session: Session, *, forzar_refresh: bool = False) -> dict:
    split = construir_dataset(session)
    ...

# DESPUÉS (standalone):
def generar_comparativa(
    X_train, y_train, X_test, y_test, df_full, fechas_test,
    *, forzar_refresh: bool = False
) -> dict:
    # split ya viene construido desde afuera
    ...
```

Y en `dataset.py`, la nueva función principal:

```python
def construir_dataset_desde_csv(csv_path: str) -> DatasetSplit:
    df = pd.read_csv(csv_path, parse_dates=["fecha"])
    df = _rellenar_dias(df)  # simplificado si el CSV ya es continuo
    df = _agregar_features(df)
    # ... split temporal, igual que antes
    return DatasetSplit(...)
```

---

## 7. MÉTRICAS DE ÉXITO POR FASE

| Fase | ¿Cómo saber que está lista? |
|---|---|
| F1: Pipeline | `python -m pytest tests/test_pipeline.py` pasa. Ranking de 12 modelos impreso en < 10s. |
| F2: Dashboard | `streamlit run` muestra dashboard con 6 páginas navegables. Toggle claro/oscuro funcional. |
| F3: i18n | 100% de strings en dashboard via `t()` (verificable con grep). Cambio ES↔EN instantáneo. |
| F4: Chat | Chat responde ≥ 80% de 50 preguntas de prueba. Voz transcribe con < 85% WER (Word Error Rate) en español. |
| F5: Reportes | Descarga genera PDF, Word y Excel con tablas + gráficos. Tiempo < 10s. |
| F6: Pulido | Cobertura ≥ 80%. README permite a un tercero instalar y ejecutar sin ayuda. |

---

## 8. CRONOGRAMA ESTIMADO

```
Semana 1-2:  Fase 1 — Pipeline + Dataset Público
Semana 3-4:  Fase 2 — Dashboard Base + Theming
Semana 5:    Fase 3 — Internacionalización (i18n)
Semana 6-7:  Fase 4 — Chat de Ayuda Contextual
Semana 8:    Fase 5 — Reportes Exportables
Semana 9-10: Fase 6 — Pulido, Tests, Documentación
────────────────────────────────────────────────
Total: 10 semanas
```

---

*Plan basado en el análisis exhaustivo de SIGECAM (ANALISIS_SIGECAM.md). Las decisiones de reutilización priorizan minimizar cambios en el código del pipeline (copia tal cual del 60% del módulo ml/) y concentrar el esfuerzo nuevo en la capa de presentación (dashboard, i18n, theming, chat) y exportación de reportes.*
