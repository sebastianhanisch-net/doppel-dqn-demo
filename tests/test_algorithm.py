"""Bausteine einzeln: Lernziel von Hand, Handbeispiel zum Maximum, Raster, Gradient, kurze Läufe."""

import itertools

import numpy as np
import pytest

import ddq_constants as C
import ddq_kern as K
import ddq_lauf as LA
import ddq_welt as W
import rb_netz as netze
import rb_rng as rng


def test_lernziel_von_hand():
    """Im Zielnetz ist Aktion 0 am größten (5), das laufende Netz wählt Aktion 2, deren Wert im Zielnetz 1 ist."""
    belohnung, ende = np.array([[-0.1]]), np.array([[0.0]])
    q_ziel, q_online = np.array([[[5.0, 2.0, 1.0, 0.0]]]), np.array([[[0.0, 1.0, 3.0, 2.0]]])
    assert K.lernziel(belohnung, q_ziel, None, ende, 0.97, False)[0, 0] == pytest.approx(-0.1 + 0.97 * 5.0)
    assert K.lernziel(belohnung, q_ziel, q_online, ende, 0.97, True)[0, 0] == pytest.approx(-0.1 + 0.97 * 1.0)
    assert K.lernziel(belohnung, q_ziel, q_online, ende + 1, 0.97, True)[0, 0] == pytest.approx(-0.1)


def test_wahl_und_bewertung_aus_demselben_netz_ist_dqn():
    q = rng.uniform(1, 1, 0, np.arange(96)).reshape(2, 12, 4)
    null = np.zeros((2, 12))
    assert np.array_equal(K.lernziel(null, q, q, null, 0.97, True), K.lernziel(null, q, q, null, 0.97, False))


def test_handbeispiel_maximum():
    """Zwei Aktionen, beide wahr 0, jede Schätzung mit je 1/2 bei +1 oder -1: das Maximum liegt im Mittel bei +0,5, die getrennte Bewertung bei 0."""
    faelle = list(itertools.product((1, -1), repeat=2))
    assert np.mean([max(a) for a in faelle]) == 0.5
    assert np.mean([b[int(np.argmax(a))] for a in faelle for b in faelle]) == 0.0


def test_raster_aufbau():
    w = W.raster()
    assert w.n == 32 and len(w.aktiv) == 25 and w.start == 24 and w.ziel == 31
    assert w.lohn[w.start, 0] == C.SCHRITTLOHN and w.folge[w.start, 2] == w.start and w.lohn[w.start, 2] == -1.0
    assert w.folge[0, 0] == 0                                                     # an der Wand bleibt man stehen


def test_gradient_gegen_numerische_ableitung():
    netz = netze.Netz(1, 3, 4, 6, 5, [0])
    x = rng.uniform(5, 9, 0, np.arange(6)).reshape(1, 2, 3)
    gewicht = rng.uniform(5, 9, 1, np.arange(8)).reshape(1, 2, 4) - 0.5

    def verlust():
        return float((netz.vor(x)[0] * gewicht).sum())

    g = netz.rueck(netz.vor(x)[1], gewicht)
    h = 1e-6
    for name, wert in netz.p.items():
        for stelle in ((0, 0, 0), tuple(np.array(wert.shape) - 1)):
            alt = wert[stelle]
            wert[stelle] = alt + h
            oben = verlust()
            wert[stelle] = alt - h
            unten = verlust()
            wert[stelle] = alt
            assert g[name][stelle] == pytest.approx((oben - unten) / (2 * h), abs=1e-5), (name, stelle)


def test_double_aendert_den_lauf_und_der_lauf_ist_wiederholbar():
    a = K.trainiere(0.3, 3e-3, False, [1], schritte=1500)
    b = K.trainiere(0.3, 3e-3, True, [1], schritte=1500)
    c = K.trainiere(0.3, 3e-3, True, [1], schritte=1500)
    assert not np.array_equal(a["Q"], b["Q"]) and np.array_equal(b["Q"], c["Q"])
    assert a["schritt"].tolist() == [500, 1000, 1500] and a["ueber"].shape == (1, 3)


def test_ein_lauf_rechnet_allein_wie_im_stapel():
    allein = K.trainiere(0.1, 3e-3, True, [2], schritte=1000)["ueber"][0]
    stapel = K.trainiere(0.1, 3e-3, True, [1, 2], schritte=1000)["ueber"][1]
    assert allein == pytest.approx(stapel, abs=1e-9)


def test_rauschen_aendert_nur_die_belohnung():
    """Gleicher Lauf mit und ohne Rauschen bis zum ersten Lernschritt: gleiche Schätzungen (gelernt wird erst ab Schritt 200)."""
    a = K.trainiere(0.0, 3e-3, False, [1], schritte=200)
    b = K.trainiere(0.3, 3e-3, False, [1], schritte=200)
    assert np.array_equal(a["Q"], b["Q"])


def test_zusammenfassung():
    z = LA.zusammenfassung(K.trainiere(0.3, 3e-3, True, [1], schritte=1000))
    assert z["schritt"] == [500, 1000] and len(z["ueber"]) == 2 and len(z["Q"]) == 32 and len(z["Q"][0]) == 4
    assert z["ende"] == pytest.approx(z["ueber"][-1], abs=1e-4)
    assert z["weg"] == (len(z["wegfelder"]) - 1 if z["wegfelder"] else 0)
