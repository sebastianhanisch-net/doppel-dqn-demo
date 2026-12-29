# Rechnet das Maximum zu hoch? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-doppel-dqn-demo.streamlit.app/)**

Stück der Linie „Vier Reparaturen für DQN“ in der „Konzepte“-Reihe der Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Die Linie nimmt ein kleines DQN und tauscht je Stück einen Baustein: hier, **wer die beste Aktion wählt und wer sie bewertet** (Double DQN). Das
Grundverfahren zeigt die [DQN-Demo](https://github.com/sebastian-hanisch/dqn-demo); die Verzerrung des Maximums beim Lernen aus Logdaten die
[Abdeckungslücke-Demo](https://github.com/sebastianhanisch-net/abdeckungsluecke-demo).

## Warum dieses Problem

Ein Lagerroboter fährt an einer Kante entlang zum Ziel und lernt mit DQN. Das Lernziel nimmt immer die größte Schätzung im nächsten Feld. Schwanken
die Schätzungen, ist die größte oft eine, die zufällig zu hoch liegt. Die Frage der Demo: **Schätzt Double DQN niedriger, und fährt der Roboter
dadurch besser?**

## Modell

- **Raster:** 4 × 8 Felder, Start unten links, Ziel unten rechts (+1), dazwischen die Klippe (−1, zurück zum Start), jeder andere Schritt −0,1,
  Abzinsung 0,97. Der kürzeste Weg hat 9 Schritte.
- **Rauschen:** Auf jede Belohnung kommt mit je ½ +σ oder −σ (σ = 0; 0,1; 0,3). Im Mittel ändert sich nichts.
- **Lernziel:** DQN nimmt den größten Wert des Zielnetzes im nächsten Feld; Double DQN wählt die Aktion mit dem laufenden Netz und bewertet sie mit
  dem Zielnetz. Alle Formeln und Regeln stehen im Expander 📐 der App.

## Methodik

- **Verfahren:** DQN in NumPy (Speicher, Zielnetz alle 100 Schritte, Huber-Verlust, Adam, ε von 1 auf 0,05), 20.000 Schritte je Lauf; beide
  Verfahren bis auf das Lernziel gleich.
- **Zufall:** SplitMix64. Der Zufalls-Seed der App ist die Nummer des Laufs; beide Verfahren sehen mit demselben Seed dieselben Würfe.
- **Messreihen:** 50 gepaarte Läufe (Nummern 50 bis 99) je Einstellung, gespeichert in `ddq_daten.json`; neu rechnen mit
  `python tools/ddq_erzeugen.py`. Die App rechnet für andere Zufalls-Seeds auf Knopfdruck zwei einzelne Läufe.
- **Überschätzung:** größter geschätzter Wert minus bester erreichbarer Wert (exakt berechnet), gemittelt über alle Felder außer Ziel und Klippe; „Mittel“ ist das Mittel
  über das Training, „Ende“ der letzte Kontrollpunkt. Null wäre richtig.
- **Politik:** Abstand der gierigen Politik zum besten Wert am Start, Mittel über das Training. „Gelöst“: am Ende höchstens 5 % unter dem besten Wert.

## Befunde (gemessen)

**Geschätzter minus bester erreichbarer Wert, Median über 50 Läufe:**

| σ | Lernrate | DQN Mittel | Double Mittel | DQN Ende | Double Ende |
|---|---|---|---|---|---|
| 0,0 | 0,001 | −0,033 | −0,054 | +0,011 | +0,004 |
| 0,0 | 0,003 | −0,020 | −0,053 | +0,007 | +0,005 |
| 0,0 | 0,01 | −0,008 | −0,083 | +0,016 | +0,011 |
| 0,1 | 0,001 | −0,019 | −0,056 | +0,026 | +0,020 |
| 0,1 | 0,003 | +0,007 | −0,056 | +0,019 | +0,010 |
| 0,1 | 0,01 | +0,007 | −0,097 | +0,029 | +0,012 |
| 0,3 | 0,001 | −0,012 | −0,055 | +0,041 | +0,041 |
| 0,3 | 0,003 | +0,100 | −0,044 | +0,031 | +0,014 |
| 0,3 | 0,01 | +0,121 | −0,095 | +0,022 | −0,021 |

- Im Mittel über das Training schätzt Double DQN in allen neun Einstellungen niedriger als DQN (39 bis 50 von 50 Läufen, Vorzeichentest,
  p < 0,001).
- Im Mittel über das Training liegt der DQN-Median nur in vier Einstellungen über dem besten Wert (σ = 0,1 und 0,3 bei Lernrate 0,003 und
  0,01), deutlich bei σ = 0,3. Am Ende des Trainings liegt er in allen neun leicht darüber.
- Double DQN ist damit nicht einfach richtiger: Im Mittel über das Training liegt sein Median in allen neun Einstellungen unter dem besten
  erreichbaren Wert. Am Ende liegt er in acht Einstellungen leicht darüber (Ausnahme: σ = 0,3 mit Lernrate 0,01).
- Am Ende des Trainings liegen die Mediane beider Verfahren höchstens 0,05 auseinander.

**Politik, Abstand zum besten Wert am Start (kleiner ist besser) und am Ende gelöste Läufe:**

| σ | Lernrate | DQN Abstand | Double Abstand | DQN gelöst | Double gelöst |
|---|---|---|---|---|---|
| 0,0 | 0,001 | 0,34 | 0,34 | 50 | 50 |
| 0,0 | 0,003 | 0,34 | 0,26 | 50 | 50 |
| 0,0 | 0,01 | 0,34 | 0,39 | 50 | 50 |
| 0,1 | 0,001 | 0,69 | 0,51 | 48 | 49 |
| 0,1 | 0,003 | 0,68 | 0,51 | 50 | 50 |
| 0,1 | 0,01 | 0,76 | 0,60 | 44 | 49 |
| 0,3 | 0,001 | 1,45 | 1,24 | 35 | 42 |
| 0,3 | 0,003 | 1,47 | 1,10 | 43 | 44 |
| 0,3 | 0,01 | 1,88 | 1,36 | 39 | 41 |

- Mit Rauschen (6 Einstellungen) ist die Politik mit Double während des Trainings besser (34 bis 45 von 50 Läufen, p < 0,01).
- Ohne Rauschen zeigt sich kein klarer Unterschied (p > 0,3).
- Wie viele Läufe am Ende gelöst sind, unterscheidet sich in keiner Einstellung klar (p > 0,05).

## Ehrliche Grenzen

- Niedriger ist nicht gleich richtig: Im Mittel über das Training unterschätzt Double DQN hier.
- Eine gleichmäßig zu hohe Schätzung muss die Wahl der Aktion nicht stören; Schätzung und Politik sind zwei Fragen.
- Alle Aussagen gelten für dieses kleine Raster, 20.000 Schritte und diese Einstellungen.
- Ein einzelner Lauf kann vom Median weit abweichen.
- Die gespeicherten Zahlen stammen von Windows. Andere Rechenbibliotheken können im letzten Bit abweichen und damit einzelne Läufe ändern.

## Verifikation

100 Tests.

- **Orakel** (`tests/test_oracle_doppel_dqn.py`): bester erreichbarer Wert gegen Politik-Iteration, Politikbewertung gegen Simulation, Lernziel
  gegen eine einfache Schleife.
- **Bausteine** (`tests/test_algorithm.py`): Lernziel von Hand, Handbeispiel zum Maximum, Gradient des Netzes gegen numerische Ableitung, Raster,
  Wiederholbarkeit.
- **Aussagen** (`tests/test_claims.py`): jede Zahl der Tabellen oben aus `ddq_daten.json` nachgerechnet, dazu ein echter Lauf gegen die Speicherung.
- **Oberfläche:** AppTest für jede Einstellung, jeden Knopf, Presets, Permalink, Layout und Footer.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `ddq_kern.py` | DQN und Double DQN: Lernziel, Läufe, Kennzahlen |
| `rb_netz.py`, `rb_rng.py` | kleines Netz mit Adam und SplitMix64-Zufall, gleich in allen Stücken der Linie |
| `ddq_welt.py` | Klippenraster und exakte Lösung |
| `ddq_lauf.py` | Zusammenfassung eines Laufs, gespeichert wie live |
| `ddq_evaluation.py` | Kennzahlen und Verdikte aus den gespeicherten Läufen |
| `ddq_daten.json`, `tools/ddq_erzeugen.py` | gespeicherte Messreihen und ihr Erzeuger |
| `ddq_visualization.py`, `ddq_layout.py`, `ddq_presets.py`, `ddq_pdf_export.py` | Abbildungen, fester Kopf, Presets und Permalink, PDF |
| `ddq_constants.py` | Einstellungen und Farben |
| `modul_frisch.py` | lädt Hilfsmodule nach einem Update neu |
| `tests/` | siehe Verifikation |

## Bewusst nicht umgesetzt

- Double Q-Learning mit zwei getrennt gelernten Tabellen (van Hasselt 2010): hier geht es um die DQN-Fassung mit Zielnetz.
- Die übrigen Bausteine der Linie (priorisiertes Replay, n-Schritt-Ziele, Dueling): je ein eigenes Stück.

## Lokal ausführen

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py --server.port 13620
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
