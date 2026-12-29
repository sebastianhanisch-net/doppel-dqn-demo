"""Presets und Permalink: vollständig, gültige Werte, und jedes Preset zeigt, was sein Hilfetext verspricht."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ddq_constants as C
import ddq_evaluation as E
import ddq_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_jedes_preset_hat_hilfe_und_gueltige_werte():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert preset["sigma"] in C.RAUSCHEN and preset["lr"] in C.LERNRATEN and 1 <= preset["seed"] <= C.SEED_MAX
        assert C.PRESET_HELP[name]


def test_erstes_preset_ist_die_standardeinstellung():
    erstes = next(iter(C.PRESETS.values()))
    assert {P.PRESET_KEYS[k]: w for k, w in erstes.items()} == {k: s.default for k, s in P.SETTING_SPECS.items()}


def test_jedes_preset_zeigt_was_es_verspricht(daten):
    verrauscht = E.paar(daten, 0.3, 3e-3, "mittel")
    assert verrauscht["dqn"] > 0 > verrauscht["doppel"] and verrauscht["p"] < 0.01
    etwas, ohne = E.paar(daten, 0.1, 3e-3, "mittel"), E.paar(daten, 0.0, 3e-3, "mittel")
    for v in (etwas, ohne):
        assert v["doppel"] < v["dqn"] and v["p"] < 0.01
    assert abs(etwas["dqn"]) < 0.05 and abs(etwas["doppel"]) < 0.1


@pytest.mark.parametrize("parameter, sigma, lr, seed", [
    ({"sigma": "0.1", "lr": "0.01", "seed": "7"}, 0.1, 1e-2, 7),
    ({"sigma": "0.6", "lr": "1", "seed": "5000"}, 0.3, 3e-3, C.SEED_MAX),
    ({"sigma": "x", "seed": "0"}, 0.3, 3e-3, 1),
    ({}, 0.3, 3e-3, 1),
])
def test_permalink(parameter, sigma, lr, seed):
    at = AppTest.from_file(APP, default_timeout=300)
    for name, wert in parameter.items():
        at.query_params[name] = wert
    at.run()
    assert not at.exception
    assert at.sidebar.radio(key="sigma_wahl").value == sigma
    assert at.sidebar.radio(key="lr_wahl").value == lr
    assert at.sidebar.number_input(key="seed_input").value == seed
