"""PDF mit der gewählten Einstellung und der Tabelle über alle Einstellungen (fpdf2, Kernschrift: nur Latin-1-Zeichen)."""

from fpdf import FPDF

import ddq_constants as C
import ddq_evaluation as E


def _latin(text: str) -> str:
    return text.replace("**", "").replace("−", "-").replace("σ", "sigma").replace("γ", "gamma")


def _text(pdf, inhalt):
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(0, 6, _latin(inhalt), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)


def build_pdf(daten: dict, sigma: float, lr: float) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Rechnet das Maximum zu hoch?", new_x="LMARGIN", new_y="NEXT")
    _text(pdf, f"Klippenraster, DQN und Double DQN. Gewählt: Belohnungsrauschen {E.komma(sigma)}, Lernrate {E.lr_text(lr)}, "
               f"{C.TRAINING['schritte']} Schritte.")
    _text(pdf, E.verdikt_schaetzung(daten, sigma, lr)[1])
    _text(pdf, E.verdikt_politik(daten, sigma, lr)[1])
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 7, "Geschätzter minus bester Wert, Mittel über das Training (Median, 50 Läufe)", new_x="LMARGIN", new_y="NEXT")
    zeilen = [("Rauschen", "Lernrate", "DQN", "Double")]
    for s in C.RAUSCHEN:
        for l in C.LERNRATEN:
            v = E.paar(daten, s, l, "mittel")
            zeilen.append((E.komma(s), E.lr_text(l), _latin(E.vorzeichen(v["dqn"])), _latin(E.vorzeichen(v["doppel"]))))
    for i, zeile in enumerate(zeilen):
        pdf.set_font("Helvetica", "B" if i == 0 else "", 10)
        for wert in zeile:
            pdf.cell(35, 7, wert, border=1)
        pdf.ln()
    return bytes(pdf.output())
