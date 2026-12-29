"""Regler-Stufen, feste Annahmen, Farben und Presets."""

RAUSCHEN = (0.0, 0.1, 0.3)
LERNRATEN = (1e-3, 3e-3, 1e-2)
DEFAULT_SIGMA = 0.3
DEFAULT_LR = 3e-3
DEFAULT_SEED = 1
SEED_MAX = 999

# Zufall: Grundwert dieser Reihe; der Zufalls-Seed der App ist die Laufnummer (Strom-Zähler in rb_rng).
GRUNDWERT = 20261227
ZEILEN, SPALTEN = 4, 8
GAMMA = 0.97
SCHRITTLOHN = -0.1              # jeder Schritt; Sturz -1, Ziel +1
TRAINING = dict(schritte=20000, ziel_alle=100, H=32, batch=32, lern_alle=2, lern_start=200, max_versuch=100, pruefe_alle=500,
                eps_ende=0.05, eps_anteil=0.3)
GELOEST_ANTEIL = 0.05           # „gelöst“: gierige Politik höchstens so viel (Anteil von |V*(Start)|) unter dem besten Wert
LAEUFE = tuple(range(50, 100))  # Läufe der gespeicherten Tabellen

FARBE_DQN = "#1f77b4"
FARBE_DOPPEL = "#ff7f0e"
FARBE_WAHR = "#8c8c8c"
FARBE_KLIPPE = "#7f4f3a"
FARBE_ZIEL = "#2ca02c"
FARBE_START = "#9467bd"
FARBE_FELD = "#eef1f5"

PRESETS = {
    "Verrauscht (Voreinstellung)": {"sigma": 0.3, "lr": 3e-3, "seed": 1},
    "Etwas Rauschen": {"sigma": 0.1, "lr": 3e-3, "seed": 1},
    "Ohne Rauschen": {"sigma": 0.0, "lr": 3e-3, "seed": 1},
}
PRESET_HELP = {
    "Verrauscht (Voreinstellung)": "Jede Belohnung wackelt um 0,3 nach oben oder unten: Das DQN rechnet im Training zu hoch.",
    "Etwas Rauschen": "Wackeln um 0,1: beide Verfahren liegen nah am besten erreichbaren Wert, Double darunter.",
    "Ohne Rauschen": "Keine Zufälligkeit in den Belohnungen: auch dann schätzt Double im Training meist niedriger.",
}
