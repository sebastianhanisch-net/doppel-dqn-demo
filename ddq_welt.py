"""Das Klippenraster: unten links Start, unten rechts Ziel, dazwischen die Klippe (Sturz: zurück zum Start). Dazu die exakte Lösung."""

from functools import lru_cache

import numpy as np

import ddq_constants as C

AKTIONEN = ("hoch", "runter", "rechts", "links")
_DELTA = ((-1, 0), (1, 0), (0, 1), (0, -1))


class Raster:
    def __init__(self, zeilen: int = C.ZEILEN, spalten: int = C.SPALTEN, gamma: float = C.GAMMA):
        self.zeilen, self.spalten, self.gamma = zeilen, spalten, gamma
        self.A, self.n = 4, zeilen * spalten
        self.start, self.ziel = (zeilen - 1) * spalten, zeilen * spalten - 1
        self.klippe = [(zeilen - 1) * spalten + c for c in range(1, spalten - 1)]
        self.folge = np.zeros((self.n, self.A), dtype=np.int64)
        self.lohn = np.zeros((self.n, self.A))
        self.ende = np.zeros((self.n, self.A), dtype=bool)
        for s in range(self.n):
            r, c = divmod(s, spalten)
            for a, (dr, dc) in enumerate(_DELTA):
                nr, nc = (r + dr, c + dc) if 0 <= r + dr < zeilen and 0 <= c + dc < spalten else (r, c)
                t = nr * spalten + nc
                if t == self.ziel:
                    self.folge[s, a], self.lohn[s, a], self.ende[s, a] = self.ziel, 1.0, True
                elif t in self.klippe:
                    self.folge[s, a], self.lohn[s, a] = self.start, -1.0
                else:
                    self.folge[s, a], self.lohn[s, a] = t, C.SCHRITTLOHN
        self.aktiv = np.array([s for s in range(self.n) if s != self.ziel and s not in self.klippe], dtype=np.int64)
        # Merkmale: Zeile (eins aus Zeilenzahl) und Spalte (eins aus Spaltenzahl)
        self.X = np.zeros((self.n, zeilen + spalten))
        for s in range(self.n):
            r, c = divmod(s, spalten)
            self.X[s, r] = 1.0
            self.X[s, zeilen + c] = 1.0

    def erwartung(self):
        """Übergangsmatrix (ohne die Ziel-Übergänge) und erwartete Belohnung je (Zustand, Aktion); Rauschen ändert das Mittel nicht."""
        P = np.zeros((self.n, self.A, self.n))
        np.add.at(P, (np.arange(self.n)[:, None], np.arange(self.A)[None, :], self.folge), (~self.ende).astype(float))
        R = self.lohn.copy()
        P[self.ziel] = 0.0
        R[self.ziel] = 0.0
        return P, R

    def optimum(self):
        P, R = self.erwartung()
        V = np.zeros(self.n)
        for _ in range(20000):
            Q = R + self.gamma * P @ V
            neu = Q.max(axis=1)
            if np.abs(neu - V).max() < 1e-11:
                return neu, Q
            V = neu
        raise RuntimeError("Value Iteration nicht konvergiert")

    def bewerte(self, pi, P=None, R=None):
        """V^π für viele deterministische Politiken: pi (S, n) -> (S, n)."""
        if P is None:
            P, R = self.erwartung()
        idx = np.arange(self.n)
        M = np.eye(self.n)[None] - self.gamma * P[idx[None, :], pi]
        return np.linalg.solve(M, R[idx[None, :], pi][:, :, None])[:, :, 0]

    def weg(self, politik) -> list:
        """Felder auf dem gierigen Weg vom Start; leer, wenn das Ziel in 100 Schritten nicht erreicht wird."""
        s, felder = self.start, [self.start]
        for _ in range(100):
            a = int(politik[s])
            felder.append(int(self.folge[s, a]))
            if self.ende[s, a]:
                return felder
            s = int(self.folge[s, a])
        return []


@lru_cache(maxsize=1)
def raster() -> Raster:
    return Raster()
