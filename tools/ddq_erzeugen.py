"""Rechnet alle vorab gerechneten Zahlen der App und schreibt ddq_daten.json.

Aufruf aus dem Demo-Ordner: python tools/ddq_erzeugen.py [Prozesse]  (Dauer je nach Rechner eine Viertelstunde und mehr)."""

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL))

import ddq_constants as C  # noqa: E402
import ddq_kern as K  # noqa: E402
import ddq_lauf as LA  # noqa: E402

ZIEL = WURZEL / "ddq_daten.json"
FELDER = ("mittel", "ende", "luecke", "geloest")


def schluessel(sigma, lr, doppel):
    return "s%g_lr%g_d%d" % (sigma, lr, int(doppel))


def _auftrag(auftrag):
    art, k, args = auftrag
    t = time.time()
    if art == "verlauf":
        sigma, lr, doppel = args
        aus = LA.ein_lauf(sigma, lr, doppel, C.DEFAULT_SEED)
    else:
        sigma, lr, doppel, laeufe = args
        kz = K.kennzahlen(K.trainiere(sigma, lr, doppel, laeufe))
        aus = {f: [round(float(v), 5) for v in kz[f]] for f in FELDER}
    return art, k, args, aus, time.time() - t


def auftraege():
    teile = [list(C.LAEUFE[i:i + 25]) for i in range(0, len(C.LAEUFE), 25)]
    aus = []
    for sigma in C.RAUSCHEN:
        for lr in C.LERNRATEN:
            for doppel in (False, True):
                k = schluessel(sigma, lr, doppel)
                aus += [("tabelle", k, (sigma, lr, doppel, t)) for t in teile]
                aus.append(("verlauf", k, (sigma, lr, doppel)))
    return aus


def main(prozesse: int):
    alle = auftraege()
    tabelle, verlauf = {}, {}
    t = time.time()
    with mp.Pool(prozesse) as pool:
        for nr, (art, k, args, aus, dauer) in enumerate(pool.imap_unordered(_auftrag, alle), 1):
            print("%3d/%d %-8s %-18s %7.1f s (gesamt %.0f s)" % (nr, len(alle), art, k, dauer, time.time() - t), flush=True)
            if art == "verlauf":
                verlauf[k] = aus
            else:
                tabelle.setdefault(k, []).append((args[3][0], aus))
    daten = {
        "tabelle": {k: {f: [w for _, teil in sorted(v, key=lambda s: s[0]) for w in teil[f]] for f in FELDER} for k, v in sorted(tabelle.items())},
        "verlauf": dict(sorted(verlauf.items())),
    }
    ZIEL.write_text(json.dumps(daten, separators=(",", ":")), encoding="utf-8")
    print("geschrieben:", ZIEL, "(%d KB)" % (ZIEL.stat().st_size // 1024))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else max(1, (os.cpu_count() or 2) // 2))
