"""Tests de cobertura i18n: verifica que todas las claves existen en ambos idiomas."""

from __future__ import annotations

import polib
import pytest


@pytest.fixture(scope="session")
def po_es():
    return polib.pofile("src/i18n/locales/es/LC_MESSAGES/messages.po")


@pytest.fixture(scope="session")
def po_en():
    return polib.pofile("src/i18n/locales/en/LC_MESSAGES/messages.po")


def test_po_files_load(po_es, po_en):
    assert len(po_es) > 50, "ES debe tener al menos 50 entradas"
    assert len(po_en) > 50, "EN debe tener al menos 50 entradas"


def test_same_number_of_keys(po_es, po_en):
    es_keys = {e.msgid for e in po_es if not e.obsolete and e.msgid}
    en_keys = {e.msgid for e in po_en if not e.obsolete and e.msgid}
    assert es_keys == en_keys, "Ambos idiomas deben tener las mismas claves"
    assert len(es_keys) > 0


def test_no_empty_translations(po_es, po_en):
    for name, po in [("ES", po_es), ("EN", po_en)]:
        for entry in po:
            if entry.obsolete or not entry.msgid:
                continue
            assert entry.msgstr, f"{name}: la clave '{entry.msgid}' no tiene traduccion"


def test_all_keys_used_in_code(po_es):
    """Verifica que la mayoria de claves del .po existan como literales en codigo."""
    import re, glob

    used_keys = set()
    src_dir = "src"
    for py_file in glob.glob(f"{src_dir}/**/*.py", recursive=True):
        with open(py_file, encoding="utf-8") as f:
            content = f.read()
        # Match t("key") and t('key')
        found = re.findall(r't\(["\']([^"\']+)["\']', content)
        used_keys.update(found)

    po_keys = {e.msgid for e in po_es if not e.obsolete and e.msgid}
    matched = po_keys & used_keys
    # Dynamic keys (chat errors via dict lookup, sidebar page_X keys, etc.)
    # are not literal in code but are valid. Allow 60%+ coverage.
    ratio = len(matched) / len(po_keys) if po_keys else 0
    print(f"\n  i18n coverage: {len(matched)}/{len(po_keys)} keys ({ratio:.1%})")
    unused = po_keys - used_keys
    if unused:
        print(f"  Dynamic keys (not literal in code): {len(unused)}")
    assert ratio > 0.60, f"Only {ratio:.1%} keys matched — expected >60%"


def test_interpolation_keys_preserved(po_es, po_en):
    """Las claves con {} placeholders deben preservarlos en ambos idiomas."""
    import re
    for name, po in [("ES", po_es), ("EN", po_en)]:
        for entry in po:
            if entry.obsolete or not entry.msgid:
                continue
            msgid_placeholders = set(re.findall(r"\{(\w+)[:\d.]*}", entry.msgid))
            msgstr_placeholders = set(re.findall(r"\{(\w+)[:\d.]*}", entry.msgstr))
            missing = msgid_placeholders - msgstr_placeholders
            assert not missing, (
                f"{name}: '{entry.msgid}' -> '{entry.msgstr}' "
                f"le faltan placeholders: {missing}"
            )


def test_translation_works():
    """Prueba end-to-end: gettext carga y traduce correctamente."""
    import gettext
    from pathlib import Path

    locales = str(Path("src/i18n/locales").resolve())

    t_es = gettext.translation("messages", localedir=locales, languages=["es"],
                                fallback=False)
    t_en = gettext.translation("messages", localedir=locales, languages=["en"],
                                fallback=False)

    assert t_es.gettext("home.title") == "Resumen Ejecutivo"
    assert t_en.gettext("home.title") == "Executive Summary"
    assert t_es.gettext("common.no_data") == "Ejecuta primero el pipeline para ver resultados."
    assert t_en.gettext("common.no_data") == "Run the pipeline first to see results."
    # Sidebar
    assert t_es.gettext("sidebar.brand") == "📊 Forecast Bench"
    assert t_en.gettext("sidebar.brand") == "📊 Forecast Bench"
    # Charts
    assert t_es.gettext("charts.historic") == "Historico"
    assert t_en.gettext("charts.historic") == "Historical"
