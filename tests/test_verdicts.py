"""Verdikte und Formate an von Hand gesetzten Werten."""

import pytest

import ddq_evaluation as E


def _daten(dqn, doppel):
    """`dqn`, `doppel`: je ein Wert für alle 50 Läufe je Feld."""
    return {"tabelle": {"s0.3_lr0.003_d0": {f: [dqn[f]] * 50 for f in dqn}, "s0.3_lr0.003_d1": {f: [doppel[f]] * 50 for f in doppel}}}


def _werte(mittel=0.0, ende=0.0, luecke=1.0, geloest=1):
    return {"mittel": mittel, "ende": ende, "luecke": luecke, "geloest": geloest}


def test_vorzeichentest_von_hand():
    assert E.vorzeichentest(0, 0) == 1.0 and E.vorzeichentest(5, 0) == pytest.approx(2 / 32)


def test_schaetzung_niedriger_mit_ueberschaetzung():
    art, text = E.verdikt_schaetzung(_daten(_werte(mittel=0.1, ende=0.03), _werte(mittel=-0.044, ende=0.014)), 0.3, 3e-3)
    assert art == "success"
    for teil in ("Ja, Double DQN schätzt niedriger", "liegt das DQN über dem besten erreichbaren Wert, Double darunter", "+0,100", "−0,044", "in 50 Läufen darunter und in 0",
                 "+0,030 und +0,014"):
        assert teil in text, teil


def test_schaetzung_niedriger_ohne_ueberschaetzung():
    art, text = E.verdikt_schaetzung(_daten(_werte(mittel=-0.03), _werte(mittel=-0.05)), 0.3, 3e-3)
    assert art == "success" and "Im Mittel über das Training überschätzt das DQN hier im Median nicht" in text


def test_schaetzung_ohne_unterschied():
    art, text = E.verdikt_schaetzung(_daten(_werte(mittel=0.1), _werte(mittel=0.1)), 0.3, 3e-3)
    assert art == "info" and "Kein klarer Unterschied" in text


@pytest.mark.parametrize("dqn, doppel, art, teil", [
    (1.0, 0.8, "success", "während des Trainings besser"),
    (0.8, 1.0, "warning", "schlechter"),
    (1.0, 1.0, "info", "kein klarer Unterschied"),
])
def test_politik(dqn, doppel, art, teil):
    a, text = E.verdikt_politik(_daten(_werte(luecke=dqn, geloest=1), _werte(luecke=doppel, geloest=0)), 0.3, 3e-3)
    assert a == art and teil in text and "DQN 50, Double 0 von 50" in text


def test_formate():
    assert E.vorzeichen(-0.044) == "−0,044" and E.vorzeichen(0.1) == "+0,100"
    assert E.weg_text(0) == "Ziel nicht erreicht" and E.weg_text(9) == "9 Schritte" and E.lr_text(3e-3) == "0,003"
    assert E.schluessel(0.0, 1e-2, True) == "s0_lr0.01_d1"
