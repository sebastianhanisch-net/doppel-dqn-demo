"""Jede Zahl der README: aus den gespeicherten Läufen nachgerechnet. Dazu ein echter Lauf gegen die Speicherung (mit Spielraum, weil
verschiedene Rechenbibliotheken im letzten Bit abweichen können)."""

import re
from pathlib import Path

import ddq_constants as C
import ddq_evaluation as E
import ddq_kern as K

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
ALLE = [(s, lr) for s in C.RAUSCHEN for lr in C.LERNRATEN]
MIT_RAUSCHEN = [(s, lr) for s, lr in ALLE if s > 0]


def test_daten_vollstaendig(daten):
    namen = {E.schluessel(s, lr, d) for s, lr in ALLE for d in (False, True)}
    assert set(daten["tabelle"]) == set(daten["verlauf"]) == namen
    assert all(len(v[f]) == len(C.LAEUFE) for v in daten["tabelle"].values() for f in ("mittel", "ende", "luecke", "geloest"))


def test_tabelle_der_schaetzungen(daten):
    for s, lr in ALLE:
        m, e = E.paar(daten, s, lr, "mittel"), E.paar(daten, s, lr, "ende")
        werte = (m["dqn"], m["doppel"], e["dqn"], e["doppel"])
        assert f"| {E.komma(s)} | {E.lr_text(lr)} | " + " | ".join(E.vorzeichen(w) for w in werte) + " |" in README, (s, lr)


def test_tabelle_der_politik(daten):
    for s, lr in ALLE:
        a, g = E.paar(daten, s, lr, "luecke"), E.paar(daten, s, lr, "geloest")
        zeile = (f"| {E.komma(s)} | {E.lr_text(lr)} | {E.komma(a['dqn'], 2)} | {E.komma(a['doppel'], 2)} | {int(g['summe_dqn'])} | "
                 f"{int(g['summe_doppel'])} |")
        assert zeile in README, zeile


def test_saetze_zur_schaetzung(daten):
    m = [E.paar(daten, s, lr, "mittel") for s, lr in ALLE]
    assert all(v["doppel"] < v["dqn"] and v["p"] < 0.001 and v["doppel"] < 0 for v in m)
    assert f"({min(v['darunter'] for v in m)} bis {max(v['darunter'] for v in m)} von 50 Läufen" in README
    zu_hoch = {(s, lr) for s, lr in ALLE if E.paar(daten, s, lr, "mittel")["dqn"] > 0}
    assert zu_hoch == {(s, lr) for s in (0.1, 0.3) for lr in (3e-3, 1e-2)}
    assert all(E.paar(daten, 0.3, lr, "mittel")["dqn"] > 5 * E.paar(daten, 0.1, lr, "mittel")["dqn"] for lr in (3e-3, 1e-2))
    for s, lr in ALLE:
        e = E.paar(daten, s, lr, "ende")
        assert abs(e["dqn"] - e["doppel"]) <= 0.05


def test_saetze_zum_ende_des_trainings(daten):
    e = {(s, lr): E.paar(daten, s, lr, "ende") for s, lr in ALLE}
    assert all(v["dqn"] > 0 for v in e.values())
    assert [k for k, v in e.items() if v["doppel"] <= 0] == [(0.3, 1e-2)]
    assert "Am Ende des Trainings liegt er in allen neun leicht darüber" in README
    assert "Am Ende liegt er in acht Einstellungen leicht darüber (Ausnahme: σ = 0,3 mit Lernrate 0,01)" in README


def test_saetze_zur_politik(daten):
    mit = [E.paar(daten, s, lr, "luecke") for s, lr in MIT_RAUSCHEN]
    assert all(v["doppel"] < v["dqn"] and v["p"] < 0.01 for v in mit)
    assert f"({min(v['darunter'] for v in mit)} bis {max(v['darunter'] for v in mit)} von 50 Läufen" in README
    assert all(E.paar(daten, 0.0, lr, "luecke")["p"] > 0.3 for lr in C.LERNRATEN)
    assert all(E.paar(daten, s, lr, "geloest")["p"] > 0.05 for s, lr in ALLE)


def test_voreinstellungen_zeigen_was_ihr_hilfetext_sagt(daten):
    stark = E.paar(daten, 0.3, 3e-3, "mittel")
    assert stark["dqn"] > 0 > stark["doppel"]
    etwas, ohne = E.paar(daten, 0.1, 3e-3, "mittel"), E.paar(daten, 0.0, 3e-3, "mittel")
    assert etwas["doppel"] < etwas["dqn"] and abs(etwas["dqn"]) < 0.1 and abs(etwas["doppel"]) < 0.1
    assert ohne["doppel"] < ohne["dqn"]


def test_ein_lauf_passt_zur_speicherung(daten):
    k = K.kennzahlen(K.trainiere(C.DEFAULT_SIGMA, C.DEFAULT_LR, False, [C.LAEUFE[0]]))
    alt = daten["tabelle"][E.schluessel(C.DEFAULT_SIGMA, C.DEFAULT_LR, False)]["mittel"][0]
    assert abs(float(k["mittel"][0]) - alt) < 0.1


def test_testzahl_der_readme():
    assert re.search(r"\d+ Tests", README)
