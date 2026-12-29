"""DQN und Double DQN im Klippenraster, für S Läufe gleichzeitig. Die eine Änderung: Bei Double DQN wählt das Online-Netz die beste Folgeaktion
und das Zielnetz bewertet sie."""

import numpy as np

import ddq_constants as C
import ddq_welt as W
import rb_netz as netze
import rb_rng as rng


def lernziel(belohnung, folge_q_ziel, folge_q_online, ende, gamma, doppel: bool):
    """y = r + γ · (1 − Ende) · Folgewert. DQN: größter Wert des Zielnetzes. Double: Wert des Zielnetzes für die Aktion, die im Online-Netz
    am größten ist. Formen: belohnung, ende (S, B); folge_q_* (S, B, A)."""
    if doppel:
        wahl = folge_q_online.argmax(axis=2)
        folgewert = np.take_along_axis(folge_q_ziel, wahl[:, :, None], axis=2)[:, :, 0]
    else:
        folgewert = folge_q_ziel.max(axis=2)
    return belohnung + gamma * (1.0 - ende) * folgewert


def trainiere(sigma: float, lr: float, doppel: bool, laeufe, schritte: int = C.TRAINING["schritte"], grundwert: int = C.GRUNDWERT) -> dict:
    """Alle `pruefe_alle` Schritte: `ueber` (Mittel über die Felder von größtem geschätztem minus bestem erreichbarem Wert) und `luecke` (bester
    Wert am Start minus Wert der gierigen Politik). Außerdem die Schätzungen Q am Ende (S, Felder, Aktionen) und die Politik."""
    w = W.raster()
    k = C.TRAINING
    batch, pruefe_alle = k["batch"], k["pruefe_alle"]
    laeufe = np.asarray(laeufe, dtype=np.int64)
    S = len(laeufe)
    reihe = np.arange(S)
    zeilen = reihe[:, None]
    P, R = w.erwartung()
    Vstern, _ = w.optimum()
    netz = netze.Netz(S, w.X.shape[1], w.A, k["H"], grundwert, laeufe)
    zielnetz = netz.kopie()
    adam = netze.Adam(netz.p)
    cap = schritte
    bs, ba, bn = (np.zeros((S, cap), dtype=np.int64) for _ in range(3))
    br, bd = np.zeros((S, cap)), np.zeros((S, cap))
    s = np.full(S, w.start, dtype=np.int64)
    dauer = np.zeros(S, dtype=np.int64)
    fall = max(1.0, k["eps_anteil"] * schritte)
    punkte, ueber, luecke = [], [], []
    for t in range(schritte):
        q = netz.vor(w.X[s][:, None, :])[0][:, 0, :]
        gleich = q >= q.max(axis=1, keepdims=True) - 1e-12
        u_tie = rng.uniform(grundwert, rng.STROM_TIEBREAK, laeufe[:, None], (t * 64 + np.arange(w.A))[None, :])
        a = np.argmax(np.where(gleich, u_tie, -1.0), axis=1)
        eps = max(k["eps_ende"], 1.0 + (k["eps_ende"] - 1.0) * t / fall)
        zufall = rng.uniform(grundwert, rng.STROM_ERKUNDEN, laeufe, t) < eps
        a = np.where(zufall, (rng.uniform(grundwert, rng.STROM_ZUFALLSAKTION, laeufe, t) * w.A).astype(np.int64), a)
        sn, r, fertig = w.folge[s, a], w.lohn[s, a].copy(), w.ende[s, a]
        if sigma > 0:
            r = r + sigma * np.where(rng.uniform(grundwert, rng.STROM_RAUSCHEN, laeufe, t) < 0.5, -1.0, 1.0)
        i = t % cap
        bs[:, i], ba[:, i], br[:, i], bn[:, i], bd[:, i] = s, a, r, sn, fertig
        dauer += 1
        neu = fertig | (dauer >= k["max_versuch"])
        s = np.where(neu, w.start, sn)
        dauer = np.where(neu, 0, dauer)
        if t >= k["lern_start"] and t % k["lern_alle"] == 0:
            u = rng.uniform(grundwert, rng.STROM_STICHPROBE, laeufe[:, None], (t * 64 + np.arange(batch))[None, :])
            j = (u * min(t + 1, cap)).astype(np.int64)
            xn = w.X[bn[zeilen, j]]
            q_online = netz.vor(xn)[0] if doppel else None
            soll = lernziel(br[zeilen, j], zielnetz.vor(xn)[0], q_online, bd[zeilen, j], w.gamma, doppel)
            qa, c = netz.vor(w.X[bs[zeilen, j]])
            aj = ba[zeilen, j][:, :, None]
            delta = np.take_along_axis(qa, aj, axis=2)[:, :, 0] - soll
            dQ = np.zeros_like(qa)
            np.put_along_axis(dQ, aj, (np.clip(delta, -1.0, 1.0) / batch)[:, :, None], axis=2)
            adam.schritt(netz.p, netz.rueck(c, dQ), lr)
        if t % k["ziel_alle"] == 0:
            zielnetz.uebernimm(netz)
        if (t + 1) % pruefe_alle == 0 or t + 1 == schritte:
            Q = netz.vor(np.broadcast_to(w.X, (S,) + w.X.shape))[0]
            V = w.bewerte(Q.argmax(axis=2), P, R)
            punkte.append(t + 1)
            ueber.append((Q.max(axis=2) - Vstern[None, :])[:, w.aktiv].mean(axis=1))
            luecke.append(Vstern[w.start] - V[:, w.start])
    return {"schritt": np.array(punkte), "ueber": np.stack(ueber, axis=1), "luecke": np.stack(luecke, axis=1), "Q": Q,
            "politik": Q.argmax(axis=2), "vstern_start": float(Vstern[w.start])}


def kennzahlen(ergebnis: dict) -> dict:
    """Je Lauf: Überschätzung (Mittel über das Training und am Ende), Lücke (Mittel) und ob die Politik am Ende gelöst ist."""
    grenze = C.GELOEST_ANTEIL * abs(ergebnis["vstern_start"])
    return {"mittel": ergebnis["ueber"].mean(axis=1), "ende": ergebnis["ueber"][:, -1], "luecke": ergebnis["luecke"].mean(axis=1),
            "geloest": (ergebnis["luecke"][:, -1] <= grenze).astype(int)}
