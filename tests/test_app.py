"""Rauchtest mit Streamlits AppTest: jede Einstellung, jeder Knopf, der Live-Lauf (mit Ersatzrechnung)."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ddq_constants as C
import ddq_lauf as LA

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**parameter) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    for name, wert in parameter.items():
        at.query_params[name] = str(wert)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


@pytest.mark.parametrize("sigma", C.RAUSCHEN)
@pytest.mark.parametrize("lr", C.LERNRATEN)
def test_jede_einstellung(sigma, lr):
    at = _app(sigma=sigma, lr=lr)
    assert len(at.metric) == 6
    assert len(list(at.success) + list(at.info) + list(at.warning)) == 2


def test_pflichtteile_der_seite():
    at = _app()
    assert at.title[0].value == "⚖️ Rechnet das Maximum zu hoch?"
    assert [e.label for e in at.expander] == ["So funktioniert die Trennung von Wahl und Bewertung", "📐 Mathematische Formulierung"]
    assert at.get("download_button") and at.selectbox(key="feld").value == 24


def test_anderes_feld():
    at = _app()
    at.selectbox(key="feld").set_value(0).run()
    assert not at.exception and at.selectbox(key="feld").value == 0


def test_jeder_button_ohne_fehler():
    namen = [b.label for b in _app().button]
    assert set(C.PRESETS) <= set(namen)
    for index in range(len(namen)):
        at = _app()
        at.button[index].click().run()
        assert not at.exception, namen[index]


def test_anderer_zufalls_seed_rechnet_erst_auf_knopfdruck(monkeypatch, daten):
    aufrufe = []

    def ersatz(sigma, lr, doppel, seed):
        aufrufe.append((sigma, lr, doppel, seed))
        return dict(daten["verlauf"]["s0.3_lr0.003_d%d" % doppel], mittel=0.2 if doppel else 0.5)

    monkeypatch.setattr(LA, "ein_lauf", ersatz)
    at = _app(seed=914)
    assert not at.metric and not aufrufe and any("noch nichts gerechnet" in i.value for i in at.info)
    at.button(key="rechnen").click().run()
    assert not at.exception and aufrufe == [(0.3, 3e-3, False, 914), (0.3, 3e-3, True, 914)]
    assert [m.value for m in at.metric][::3] == ["+0,500", "+0,200"]
