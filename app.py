"""Rechnet das Maximum zu hoch? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import modul_frisch

modul_frisch.aktualisieren(__file__)

import streamlit as st

import ddq_constants as C
import ddq_evaluation as E
import ddq_lauf as LA
import ddq_welt as W
from ddq_layout import dunkles_design, kopf_css
from ddq_pdf_export import build_pdf
from ddq_presets import (
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from ddq_visualization import build_aktionen, build_raster, build_ueber

modul_frisch.aktualisieren(__file__)

st.set_page_config(page_title="Rechnet das Maximum zu hoch? – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _daten():
    return E.lade_daten()


@st.cache_data(show_spinner="Zwei Läufe werden gerechnet (kann eine Minute dauern) ...", max_entries=30)
def _live(sigma: float, lr: float, seed: int) -> tuple:
    return LA.ein_lauf(sigma, lr, False, seed), LA.ein_lauf(sigma, lr, True, seed)


@st.cache_data(show_spinner=False)
def _wahre_werte():
    return W.raster().optimum()[1].tolist()


daten = _daten()

st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⚖️ Rechnet das Maximum zu hoch?")
st.markdown(
    """
Ein Lagerroboter fährt an einer Kante entlang zum Ziel und lernt mit **DQN**: Ein kleines neuronales Netz schätzt für jedes Feld und jede
Richtung, wie viel noch zu holen ist. Sein Lernziel nimmt immer die **größte** Schätzung im nächsten Feld. Schwanken die Schätzungen, ist die
größte oft eine, die zufällig zu hoch liegt. **Double DQN** trennt deshalb Wahl und Bewertung. Weiter unten: die **Kernfrage**,
**Warum das Maximum täuscht** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert die Trennung von Wahl und Bewertung", expanded=True):
    st.markdown(
        """
1. Das Netz wird laufend verändert. Eine Kopie, das **Zielnetz**, bleibt dazwischen 100 Schritte lang gleich und liefert die Werte für das
   Lernziel.
2. **DQN:** Lernziel = Belohnung + 0,97 × größter Wert des Zielnetzes im nächsten Feld.
3. **Double DQN:** Das laufende Netz **wählt** die Richtung mit der größten Schätzung, das Zielnetz **bewertet** genau diese Richtung.

**Ein Beispiel:** zwei Richtungen, beide wahr 0, jede Schätzung unabhängig von der anderen mit je ½ bei +1 oder −1. Das Maximum ist im Mittel **+0,5**, obwohl beide 0
wert sind. Wählt eine erste Schätzung und bewertet eine zweite, davon unabhängige, ist das Mittel **0**. Im Netz sind laufendes Netz und
Zielnetz nicht unabhängig; die Verzerrung verschwindet deshalb nicht von selbst.
"""
    )

st.caption("🔗 Die Adresszeile spiegelt die Einstellungen wider: kopieren, um einen Fall zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()
    st.header("⚙️ Einstellungen")
    sigma = st.radio("Rauschen der Belohnung (σ)", C.RAUSCHEN, horizontal=True, key="sigma_wahl", format_func=E.komma,
                     help="Auf jede Belohnung kommt mit je ½ +σ oder −σ. Im Mittel ändert sich nichts.")
    lr = st.radio("Lernrate", C.LERNRATEN, horizontal=True, key="lr_wahl", format_func=E.lr_text, help="Schrittweite von Adam, für beide gleich.")
    seed = st.number_input("Zufalls-Seed", 1, C.SEED_MAX, key="seed_input", step=1, help="Nummer des Laufs; er bestimmt alle Würfe.")
    st.button("🎲 Neuer Zufalls-Seed", width="stretch", on_click=randomize_seed)

sync_query_params({"sigma_wahl": sigma, "lr_wahl": lr, "seed_input": int(seed)})
seed = int(seed)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
st.caption(f"Raster mit {C.ZEILEN} × {C.SPALTEN} Feldern: Start unten links, Ziel unten rechts (+1), dazwischen die Klippe (−1, zurück zum "
           "Start), jeder andere Schritt −0,1. 20.000 Schritte je Lauf.")

if seed == C.DEFAULT_SEED:
    lauf = tuple(daten["verlauf"][E.schluessel(sigma, lr, d)] for d in (False, True))
else:
    gerechnet = st.session_state.setdefault("gerechnet", set())
    if (sigma, lr, seed) not in gerechnet and st.button("▶ Diesen Lauf rechnen", key="rechnen", type="primary"):
        gerechnet.add((sigma, lr, seed))
    lauf = _live(sigma, lr, seed) if (sigma, lr, seed) in gerechnet else None

if lauf is None:
    st.info(f"Für den Zufalls-Seed {seed} ist noch nichts gerechnet. Ein Klick rechnet die zwei Läufe. Die Kernfrage unten gilt für 50 Läufe "
            "und steht sofort da.")
else:
    dqn, doppel = lauf
    hilfe_mittel = "Größter geschätzter Wert minus bester erreichbarer Wert, gemittelt über alle Felder außer Ziel und Klippe und über das ganze Training."
    for name, r in (("DQN", dqn), ("Double DQN", doppel)):
        st.markdown(f"**{name}**: geschätzter minus bester erreichbarer Wert, dazu der gelernte Weg")
        m1, m2, m3 = st.columns(3)
        m1.metric("Im Training", E.vorzeichen(r["mittel"]), help=hilfe_mittel)
        m2.metric("Am Ende", E.vorzeichen(r["ende"]))
        m3.metric("Gelernter Weg", E.weg_text(r["weg"]), help="Weg, wenn der Roboter am Ende immer die beste Schätzung nimmt. "
                                                               "Der kürzeste Weg hat 9 Schritte.")
    st.caption(f"Ein Lauf (Zufalls-Seed {seed}). Negative Werte heißen: Im Mittel über die Felder wird zu niedrig geschätzt. Die Aussage über 50 Läufe steht bei der "
               "Kernfrage.")
    st.plotly_chart(build_ueber(dqn, doppel), width="stretch", key=f"ueber_{sigma}_{lr}_{seed}", config={"displayModeBar": False})
    wege = {"DQN": dqn["wegfelder"], "Double DQN": doppel["wegfelder"]}
    st.plotly_chart(build_raster(wege), width="stretch", key=f"raster_{sigma}_{lr}_{seed}", config={"displayModeBar": False})

st.download_button("📄 Ergebnis als PDF", data=build_pdf(daten, sigma, lr), file_name="double_dqn.pdf", mime="application/pdf")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Schätzt Double DQN niedriger, und hilft das?")
for art, text in (E.verdikt_schaetzung(daten, sigma, lr), E.verdikt_politik(daten, sigma, lr)):
    getattr(st, art)(text)

zeilen = ["| Rauschen σ | Lernrate | DQN | Double |", "|---|---|---|---|"]
for s_ in C.RAUSCHEN:
    for l_ in C.LERNRATEN:
        v = E.paar(daten, s_, l_, "mittel")
        zeilen.append(f"| {E.komma(s_)} | {E.lr_text(l_)} | {E.vorzeichen(v['dqn'])} | {E.vorzeichen(v['doppel'])} |")
st.markdown("**Geschätzter minus bester erreichbarer Wert, Mittel über das Training, Median über 50 Läufe.** Null wäre richtig.\n\n"
            + "\n".join(zeilen))

st.markdown("---")

# --- Warum ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🔍 Warum das Maximum täuscht")
if lauf is None:
    st.info("Nach dem Rechnen des Laufs stehen hier die Schätzungen eines Feldes neben den wahren Werten.")
else:
    w = W.raster()
    felder = [int(s) for s in w.aktiv]
    feld = st.selectbox("Feld", felder, index=felder.index(w.start), key="feld",
                        format_func=lambda s: f"Zeile {s // w.spalten + 1}, Spalte {s % w.spalten + 1}" + (" (Start)" if s == w.start else ""))
    wahr = _wahre_werte()[feld]
    st.plotly_chart(build_aktionen(dqn["Q"][feld], doppel["Q"][feld], wahr), width="stretch", key=f"aktionen_{sigma}_{lr}_{seed}_{feld}",
                    config={"displayModeBar": False})
    st.caption(
        "Schätzungen des laufenden Netzes am Ende des Trainings. Größte je Feld: DQN "
        f"{E.komma(max(dqn['Q'][feld]), 3)}, Double {E.komma(max(doppel['Q'][feld]), 3)}, wahr {E.komma(max(wahr), 3)}. Ins Lernziel geht bei DQN das Maximum des "
        "Zielnetzes ein, bei Double der Wert des Zielnetzes für die Richtung, die das laufende Netz für die beste hält."
    )

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was das heißt |
|---|---|
| **Niedriger ist nicht gleich richtig** | Double DQN kann unter dem wahren Wert liegen. |
| **Schätzung und Politik sind zweierlei** | Eine gleichmäßig zu hohe Schätzung muss die Wahl der Aktion nicht stören. |
| **Am Ende ist der Abstand kleiner** | Die großen Unterschiede liegen im Training; die Tabelle mittelt darüber. |
| **Ein kleines Raster** | Alle Aussagen gelten für diese Welt, 20.000 Schritte und diese Einstellungen. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Gegeben** sind Übergänge (Feld, Aktion, Belohnung, nächstes Feld) aus dem Speicher. **Gesucht** ist eine Schätzung $Q(s,a)$ der künftigen,
abgezinsten Belohnung.

| Symbol | Bedeutung |
|---|---|
| $s, a, r, s'$ | Feld, Aktion, Belohnung, nächstes Feld |
| $\gamma = 0{,}97$ | Abzinsung |
| $Q$, $Q^-$ | laufendes Netz und Zielnetz |
| $V^*(s)$ | bester erreichbarer Wert im Feld $s$, exakt berechnet |
| $\sigma$ | Rauschen der Belohnung |

$$\text{DQN:}\quad y = r + \gamma \max_{a'} Q^-(s',a') \qquad
\text{Double:}\quad y = r + \gamma\, Q^-\big(s', \arg\max_{a'} Q(s',a')\big)$$
Endet der Versuch am Ziel, ist $y = r$. **Gemessen** wird $\frac{1}{|S|}\sum_{s \in S} \big(\max_a Q(s,a) - V^*(s)\big)$ über alle Felder $S$ außer
Ziel und Klippe, alle 500 Schritte.

**Regeln zum Nachbauen.** Eingabe: Zeile und Spalte (je eins aus der Zahl). Netz: eine gemeinsame Schicht und ein Kopf mit einer zweiten
Schicht, je 32 Einheiten (ReLU), Huber-Verlust, Adam. 20.000 Schritte, ein Versuch höchstens 100 Schritte, ε linear von 1 auf 0,05 über die
ersten 30 %, Stapel 32, ein Lernschritt je zwei Schritte ab Schritt 200, Zielnetz alle 100 Schritte. Zufall: SplitMix64; der Zufalls-Seed ist
die Nummer des Laufs, die Tabellen rechnen die Läufe 50 bis 99.

**Literatur.** van Hasselt, H., Guez, A. und Silver, D. (2016): *Deep Reinforcement Learning with Double Q-learning.* AAAI 2016, arXiv
1509.06461. van Hasselt, H. (2010): *Double Q-learning.* NIPS 23.
"""
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
