"""Ein Lauf für die Anzeige: gleiche Zusammenfassung, ob vorab gespeichert (tools/ddq_erzeugen.py) oder live in der App gerechnet."""

import ddq_kern as K
import ddq_welt as W


def zusammenfassung(ergebnis: dict) -> dict:
    """Aus dem Ergebnis eines Laufs: Kurven, Kennzahlen, Länge des gierigen Wegs (0 = Ziel nicht erreicht) und die Schätzungen am Ende."""
    k = K.kennzahlen(ergebnis)
    weg = W.raster().weg(ergebnis["politik"][0])
    return {
        "schritt": [int(t) for t in ergebnis["schritt"]],
        "ueber": [round(float(v), 4) for v in ergebnis["ueber"][0]],
        "mittel": round(float(k["mittel"][0]), 4),
        "ende": round(float(k["ende"][0]), 4),
        "geloest": int(k["geloest"][0]),
        "weg": len(weg) - 1 if weg else 0,
        "wegfelder": [int(s) for s in weg],
        "Q": [[round(float(v), 3) for v in zeile] for zeile in ergebnis["Q"][0]],
    }


def ein_lauf(sigma: float, lr: float, doppel: bool, seed: int) -> dict:
    return zusammenfassung(K.trainiere(sigma, lr, doppel, [seed]))
