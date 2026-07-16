.PHONY: run test test-cov lint i18n-extract i18n-compile clean

PORT ?= 8001

run:
	.venv/bin/python -m uvicorn src.web.main:app --host 0.0.0.0 --port $(PORT) --reload

test:
	.venv/bin/python -m pytest tests/ --ignore=src -q --tb=short

test-cov:
	.venv/bin/python -m pytest tests/ --ignore=src -q --tb=no \
		--cov=src/pipeline --cov-report=term-missing

lint:
	.venv/bin/python -m ruff check src/ tests/

i18n-extract:
	@echo "Extraer strings manualmente: revisa src/i18n/locales/*/LC_MESSAGES/messages.po"
	@echo "Agrega nuevas claves msgid/msgstr y ejecuta make i18n-compile"

i18n-compile:
	.venv/bin/python -c "\
import polib, os; \
for lang in ['es', 'en']: \
    po = polib.pofile(f'src/i18n/locales/{lang}/LC_MESSAGES/messages.po'); \
    po.save_as_mofile(f'src/i18n/locales/{lang}/LC_MESSAGES/messages.mo'); \
    print(f'{lang}: {len(po)} keys compiled')"

clean:
	rm -rf reports_output/*.xlsx reports_output/*.docx reports_output/*.pdf
	rm -rf models/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
