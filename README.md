# Forecast Benchmark — Software de Validacion de Pipeline de Forecasting

Dashboard interactivo que compara 12 modelos de forecasting (4 ML + 6 estadisticos + 2 hibridos) sobre un dataset publico de retail (Kaggle Store Item Demand Forecasting Challenge).

**Basado en el pipeline ML de SIGECAM** (Sistema de Gestion del Camal Municipal).

---

## Stack

| Capa | Tecnologia |
|---|---|
| Dashboard | Streamlit 1.59+ |
| ML / Stats | scikit-learn 1.9, statsmodels 0.14, scipy 1.18 |
| Datos | pandas 3.0, numpy 2.5 |
| i18n | gettext + Babel/polib (ES/EN) |
| Chat IA | Gemini Flash (opcional) |
| STT | Google Web Speech API |
| Reportes | ReportLab (PDF), openpyxl (Excel), python-docx (Word) |
| Graficos | matplotlib, plotly |
| Tests | pytest 9+ con pytest-cov |

## Requisitos

- Python >= 3.12
- PortAudio (para pyaudio / reconocimiento de voz)

### Instalar PortAudio (Linux)

```bash
sudo apt install portaudio19-dev
```

### Instalar dependencias Python

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecutar

```bash
streamlit run src/dashboard/app.py
```

Abre http://localhost:8502 en tu navegador.

## Estructura del proyecto

```
.
├── data/
│   └── dataset_publico.csv       # Store 2, Item 28 (1826 dias, 2013-2017)
├── src/
│   ├── pipeline/                 # Nucleo de forecasting (adaptado de SIGECAM)
│   │   ├── dataset.py            # Feature engineering desde CSV
│   │   ├── modelos.py            # 4 modelos ML (Ridge, RF, GBR, MLP)
│   │   ├── baselines.py          # 6-7 modelos estadisticos
│   │   ├── hibridos.py           # 2 modelos hibridos
│   │   ├── orquestador.py        # Comparativa 4 modelos + forecast
│   │   ├── validacion.py         # Ranking 12 modelos + CV + tests
│   │   ├── tuning.py             # RandomizedSearchCV
│   │   ├── pruebas_estadisticas.py  # ADF, KPSS, Ljung-Box, etc.
│   │   └── persistencia.py       # Serializacion joblib
│   ├── dashboard/                # UI Streamlit
│   │   ├── app.py                # Entry point
│   │   ├── pages/                # 7 paginas (home, comparativa, ...)
│   │   └── components/           # sidebar, theme, charts, chat
│   ├── i18n/                     # Internacionalizacion ES/EN (125 claves)
│   ├── chat/                     # FAQ + Gemini + STT
│   └── reports/                  # Generacion PDF/Word/Excel
├── reports_output/               # Archivos generados
├── tests/                        # 60+ tests
├── .streamlit/config.toml        # Tema base
├── requirements.txt
├── Makefile
├── README.md
└── reproducibility.md
```

## Como reproducir los resultados del articulo

1. Instalar dependencias (ver arriba)
2. Ejecutar tests: `make test`
3. Abrir dashboard: `make run`
4. Los resultados del pipeline estan cacheados 1 hora. Para forzar reentrenamiento, recargar la pagina.

**Semillas:** `random_state=42` en todos los modelos scikit-learn. `numpy.random.seed(42)` en scripts de generacion. Los modelos de statsmodels son deterministicos.

**Versiones de librerias vs SIGECAM:** Este software usa Python 3.14, scikit-learn 1.9.0 y pandas 3.0.3 (vs Python 3.12, scikit-learn 1.5.2 y pandas 2.2.3 en SIGECAM). El pipeline de modelos es el mismo codigo fuente — las diferencias de version no afectan la validez metodologica porque:
- scikit-learn 1.9.0 es backward-compatible; los mismos hiperparametros producen resultados identicos
- pandas 3.0.3 mantiene la misma API para lecturas CSV y operaciones de feature engineering
- Las metricas (MAE, RMSE, R2, etc.) son calculos matematicos deterministicos

## Comandos

| Comando | Descripcion |
|---|---|
| `make run` | Iniciar dashboard |
| `make test` | Correr suite de tests |
| `make test-cov` | Tests con cobertura |
| `make lint` | Ruff linter |
| `make i18n-compile` | Compilar .po a .mo |
| `make clean` | Limpiar outputs |

## Licencia

Proyecto academico — articulo cientifico. Basado en SIGECAM (Crishtian Paz, UNT, 2026).
