"""Kennzahlen, Verdikte und Zahlenformate. Alle Tabellenwerte kommen aus ddq_daten.json (tools/ddq_erzeugen.py)."""

import json
from functools import lru_cache
from math import comb
from pathlib import Path
from statistics import median

import ddq_constants as C

DATEN = Path(__file__).resolve().parent / "ddq_daten.json"


@lru_cache(maxsize=1)
def lade_daten() -> dict:
    return json.loads(DATEN.read_text(encoding="utf-8"))


def schluessel(sigma: float, lr: float, doppel: bool) -> str:
    return "s%g_lr%g_d%d" % (sigma, lr, int(doppel))


def vorzeichentest(besser: int, schlechter: int) -> float:
    """Zweiseitiger Vorzeichentest für gepaarte Läufe; Gleichstände zählen nicht."""
    m = besser + schlechter
    if m == 0:
        return 1.0
    k = min(besser, schlechter)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)


def paar(daten: dict, sigma: float, lr: float, feld: str) -> dict:
    """Ein Feld für beide Verfahren: Mediane und in wie vielen der 50 Läufe Double darunter bzw. darüber liegt."""
    a, b = daten["tabelle"][schluessel(sigma, lr, False)][feld], daten["tabelle"][schluessel(sigma, lr, True)][feld]
    darunter = sum(y < x for x, y in zip(a, b))
    darueber = sum(y > x for x, y in zip(a, b))
    return {"dqn": median(a), "doppel": median(b), "darunter": darunter, "darueber": darueber, "p": vorzeichentest(darunter, darueber),
            "laeufe": len(a), "summe_dqn": sum(a), "summe_doppel": sum(b)}


def verdikt_schaetzung(daten: dict, sigma: float, lr: float) -> tuple[str, str]:
    """Erste Frage: Schätzt Double niedriger? Gemessen am Mittel über das Training, dazu der Stand am Ende."""
    v, e = paar(daten, sigma, lr, "mittel"), paar(daten, sigma, lr, "ende")
    zahlen = (f"Geschätzter minus bester erreichbarer Wert, Mittel über das Training, Median über {v['laeufe']} Läufe: DQN "
              f"**{vorzeichen(v['dqn'])}**, Double **{vorzeichen(v['doppel'])}**; Double lag in {v['darunter']} Läufen darunter und in "
              f"{v['darueber']} darüber. Am Ende des Trainings: {vorzeichen(e['dqn'])} und {vorzeichen(e['doppel'])}.")
    if v["p"] < 0.01 and v["doppel"] < v["dqn"]:
        anfang = "**Ja, Double DQN schätzt niedriger.** "
        if v["dqn"] <= 0:
            anfang += "Im Mittel über das Training überschätzt das DQN hier im Median nicht; Double liegt dabei noch tiefer. "
        elif v["doppel"] < 0:
            anfang += "Im Mittel über das Training liegt das DQN über dem besten erreichbaren Wert, Double darunter. "
        return "success", anfang + zahlen
    return "info", "**Kein klarer Unterschied in der Schätzung.** " + zahlen


def verdikt_politik(daten: dict, sigma: float, lr: float) -> tuple[str, str]:
    """Zweite Frage: Ist die gelernte Politik dadurch besser? Gemessen an der Lücke zum besten Wert am Start (kleiner ist besser)."""
    l, g = paar(daten, sigma, lr, "luecke"), paar(daten, sigma, lr, "geloest")
    zahlen = (f"Abstand der gierigen Politik zum besten Wert am Start, Mittel über das Training, Median: DQN **{komma(l['dqn'], 2)}**, Double "
              f"**{komma(l['doppel'], 2)}** (kleiner ist besser; Double besser in {l['darunter']} Läufen, schlechter in {l['darueber']}). "
              f"Am Ende gelöst: DQN {int(g['summe_dqn'])}, Double {int(g['summe_doppel'])} von {l['laeufe']} Läufen.")
    if l["p"] < 0.01 and l["doppel"] < l["dqn"]:
        return "success", "**Die Politik ist mit Double während des Trainings besser.** " + zahlen
    if l["p"] < 0.01 and l["doppel"] > l["dqn"]:
        return "warning", "**Die Politik ist mit Double schlechter, obwohl niedriger geschätzt wird.** " + zahlen
    return "info", "**Für die Politik zeigt sich kein klarer Unterschied.** " + zahlen


def weg_text(weg: int) -> str:
    return "Ziel nicht erreicht" if weg == 0 else f"{weg} Schritte"


def vorzeichen(x: float, stellen: int = 3) -> str:
    return f"{x:+.{stellen}f}".replace(".", ",").replace("-", "−")


def komma(x: float, stellen: int = 1) -> str:
    return f"{x:.{stellen}f}".replace(".", ",").replace("-", "−")


def lr_text(lr: float) -> str:
    return ("%g" % lr).replace(".", ",")
