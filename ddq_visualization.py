"""Plotly-Figuren. Alle Achsen sind fest (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import ddq_constants as C
import ddq_welt as W


def _fest(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def build_raster(wege: dict) -> go.Figure:
    """Zwei Klippenraster mit dem gierigen Weg. `wege`: {Titel: Liste der Felder; leer = Ziel nicht erreicht}."""
    w = W.raster()
    fig = make_subplots(rows=1, cols=len(wege), subplot_titles=list(wege), horizontal_spacing=0.06)
    for spalte, (_, felder) in enumerate(wege.items(), start=1):
        for s in range(w.n):
            r, c = divmod(s, w.spalten)
            farbe = C.FARBE_KLIPPE if s in w.klippe else C.FARBE_ZIEL if s == w.ziel else C.FARBE_START if s == w.start else C.FARBE_FELD
            fig.add_shape(type="rect", x0=c - 0.48, x1=c + 0.48, y0=r - 0.48, y1=r + 0.48, line_width=0, fillcolor=farbe, layer="below",
                          row=1, col=spalte)
        fig.add_annotation(x=(w.spalten - 1) / 2, y=w.zeilen - 1, text="Klippe", showarrow=False, font=dict(color="#ffffff"), row=1, col=spalte)
        farbe = C.FARBE_DQN if spalte == 1 else C.FARBE_DOPPEL
        if felder:
            fig.add_trace(go.Scatter(x=[s % w.spalten for s in felder], y=[s // w.spalten for s in felder], mode="lines+markers",
                                     line=dict(color=farbe, width=4), marker=dict(size=8), showlegend=False, hoverinfo="skip"), row=1, col=spalte)
        else:
            fig.add_annotation(x=(w.spalten - 1) / 2, y=1, text="Ziel wird nicht erreicht", showarrow=False, font=dict(size=15), row=1, col=spalte)
        fig.add_trace(go.Scatter(x=[0, w.spalten - 1], y=[0, w.zeilen - 1], mode="markers", marker=dict(opacity=0), hoverinfo="skip",
                                 showlegend=False), row=1, col=spalte)
        fig.update_xaxes(range=[-0.55, w.spalten - 0.45], visible=False, row=1, col=spalte)
        fig.update_yaxes(range=[w.zeilen - 0.45, -0.55], visible=False, row=1, col=spalte)
    fig.update_layout(height=230, margin=dict(l=5, r=5, t=30, b=5), plot_bgcolor="rgba(0,0,0,0)")
    return _fest(fig)


def build_ueber(dqn: dict, doppel: dict) -> go.Figure:
    """Geschätzter minus bester erreichbarer Wert über die Trainingsschritte, mit der Nulllinie."""
    fig = go.Figure()
    for lauf, farbe, name in ((dqn, C.FARBE_DQN, "DQN"), (doppel, C.FARBE_DOPPEL, "Double DQN")):
        fig.add_trace(go.Scatter(x=lauf["schritt"], y=lauf["ueber"], mode="lines", name=name, line=dict(color=farbe, width=3),
                                 hovertemplate="%{x} Schritte: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=C.FARBE_WAHR, dash="dash"))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="bester erreichbarer Wert", line=dict(color=C.FARBE_WAHR, dash="dash")))
    werte = dqn["ueber"] + doppel["ueber"] + [0.0]
    rand = 0.08 * (max(werte) - min(werte)) + 0.01
    fig.update_xaxes(title_text="Schritte im Training", range=[0, dqn["schritt"][-1]])
    fig.update_yaxes(title_text="geschätzt minus bester Wert", range=[min(werte) - rand, max(werte) + rand])
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22), separators=",.",
                      plot_bgcolor="rgba(0,0,0,0)")
    return _fest(fig)


def build_aktionen(dqn: list, doppel: list, wahr: list) -> go.Figure:
    """Die vier Schätzungen eines Feldes am Ende des Trainings neben den wahren Werten."""
    fig = go.Figure()
    for werte, farbe, name in ((dqn, C.FARBE_DQN, "DQN"), (doppel, C.FARBE_DOPPEL, "Double DQN"), (wahr, C.FARBE_WAHR, "wahrer Wert")):
        fig.add_trace(go.Bar(x=list(W.AKTIONEN), y=[float(v) for v in werte], name=name, marker_color=farbe,
                             hovertemplate="%{x}: %{y:.3f}<extra></extra>"))
    fig.update_yaxes(title_text="Wert der Aktion")
    fig.update_layout(height=320, barmode="group", margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.18), separators=",.",
                      plot_bgcolor="rgba(0,0,0,0)")
    return _fest(fig)
