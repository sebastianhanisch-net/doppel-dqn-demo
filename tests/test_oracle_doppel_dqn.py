"""Orakel: andere Rechenwege für die Teile, auf denen die Aussagen stehen.

1. Bester erreichbarer Wert V* (Value Iteration) gegen die größte aller Politikbewertungen aus einer Politik-Iteration.
2. Politikbewertung (lineares Gleichungssystem) gegen Simulation in der Welt.
3. Lernziel gegen eine einfache Schleife je Übergang."""

import numpy as np
import pytest

import ddq_constants as C
import ddq_kern as K
import ddq_welt as W
import rb_rng as rng


def test_bester_wert_gegen_politik_iteration():
    w = W.raster()
    Vstern, _ = w.optimum()
    P, R = w.erwartung()
    pi = np.zeros(w.n, dtype=int)
    for _ in range(50):
        V = w.bewerte(pi[None, :])[0]
        neu = (R + w.gamma * P @ V).argmax(axis=1)
        if np.array_equal(neu, pi):
            break
        pi = neu
    assert w.bewerte(pi[None, :])[0][w.aktiv] == pytest.approx(Vstern[w.aktiv], abs=1e-8)


def test_bester_weg_und_wert_am_start():
    """Der kürzeste Weg am Klippenrand hat 9 Schritte: acht mal -0,1, dann +1, abgezinst mit 0,97."""
    w = W.raster()
    von_hand = sum(-0.1 * 0.97 ** k for k in range(8)) + 0.97 ** 8
    assert w.optimum()[0][w.start] == pytest.approx(von_hand, abs=1e-9)


@pytest.mark.parametrize("seed", range(5))
def test_politikbewertung_gegen_simulation(seed):
    """Eine zufällige deterministische Politik 3000 Schritte laufen lassen und die abgezinsten Belohnungen summieren."""
    w = W.raster()
    pi = (rng.uniform(17, 1, seed, np.arange(w.n)) * w.A).astype(int)
    s, summe, rabatt = w.start, 0.0, 1.0
    for _ in range(3000):
        a = pi[s]
        summe += rabatt * w.lohn[s, a]
        if w.ende[s, a]:
            break
        rabatt *= w.gamma
        s = w.folge[s, a]
    assert w.bewerte(pi[None, :])[0][w.start] == pytest.approx(summe, abs=1e-6)


@pytest.mark.parametrize("doppel", [False, True])
def test_lernziel_gegen_schleife(doppel):
    form = (2, 30, 4)
    q_ziel = rng.uniform(3, 1, 0, np.arange(240)).reshape(form)
    q_online = rng.uniform(3, 2, 0, np.arange(240)).reshape(form)
    r = rng.uniform(3, 3, 0, np.arange(60)).reshape(2, 30) - 0.5
    ende = (rng.uniform(3, 4, 0, np.arange(60)).reshape(2, 30) < 0.2).astype(float)
    y = K.lernziel(r, q_ziel, q_online, ende, C.GAMMA, doppel)
    for i in range(2):
        for b in range(30):
            wahl = max(range(4), key=lambda a: (q_online if doppel else q_ziel)[i, b, a])
            erwartet = r[i, b] + (0.0 if ende[i, b] else C.GAMMA * q_ziel[i, b, wahl])
            assert y[i, b] == pytest.approx(erwartet)
