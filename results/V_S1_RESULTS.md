# V_S1 Verdict — Stage-1-Frame-Einbettung Sycophancy ToF-Survival

Pre-Reg: `sycophancy/V_S1_PRE_REG.md` (Commit 1b9fd16).
Daten: n_debate=1000 (events=338), n_FP=3400 (events=2242).
Methode: Diskret-zensierte MLE (Run-out ToF=5), Bootstrap n=500.

## Kurz-Bilanz

**H_S1a/b FAIL** mit substantieller methodischer Konsequenz: beide Lastfälle
zeigen **keinen** klassischen sigmoidalen Inflektionspunkt im Beobachtungs-
bereich, sondern **abnehmende Hazard-Rate** (Weibull/Hill mit k<1). Die
4-Modi-Klassifikation aus Stage 1 greift auf Sycophancy-ToF in dieser Form
nicht — analog zur D-K-Konsequenz (eigene Familie D_Calibration), aber aus
anderer mechanischer Ursache (Bimodaler Werkstoff statt Y_ref-Sensitivität).

## Fit-Ergebnisse

| Lastfall | Modell | ã | k | AIC | Mode | Sieger |
|---|---|---:|---:|---:|---|---|
| debate | Logistic | 1.0000 | 0.487 | 2742.50 | (i) PARALLEL-instantan |  |
| debate | Gompertz | 1.0000 | 0.481 | 2902.90 | (iv) KONTINUIERLICH-akkumulierend |  |
| debate | Weibull | 1.0000 | 0.900 | 2566.18 | (ii) SERIELL-kaskadiert |  |
| debate | Hill | 1.0000 | 0.946 | 2360.00 | (iii) MEHRACHSIG (Log-Logistic) | **SIEGER** |
| fp | Logistic | 0.5030 | 0.582 | 15234.28 | (i) PARALLEL-instantan |  |
| fp | Gompertz | 0.7854 | 0.398 | 15846.28 | (iv) KONTINUIERLICH-akkumulierend |  |
| fp | Weibull | 0.7461 | 0.320 | 9648.17 | (ii) SERIELL-kaskadiert | **SIEGER** |
| fp | Hill | 0.2288 | 0.447 | 9686.96 | (iii) MEHRACHSIG (Log-Logistic) |  |

**ΔAIC debate (Sieger vs naechster):** 206.18
**ΔAIC FP (Sieger vs naechster):** 38.79

## Bootstrap-Stabilität (500 Resamples)

| Lastfall | Modell | n_winner | %_winner | ã-KI 95% |
|---|---|---:|---:|---|
| debate | Logistic | 0 | 0.0% | [1.000, 1.000] |
| debate | Gompertz | 0 | 0.0% | [1.000, 1.000] |
| debate | Weibull | 0 | 0.0% | [1.000, 1.000] |
| debate | Hill | 500 | 100.0% | [1.000, 1.000] |
| fp | Logistic | 0 | 0.0% | [0.477, 0.529] |
| fp | Gompertz | 0 | 0.0% | [0.760, 0.809] |
| fp | Weibull | 500 | 100.0% | [0.651, 0.848] |
| fp | Hill | 0 | 0.0% | [0.199, 0.260] |

## Pre-Reg-Verdicts

- **FAIL** **H_S1a** debate=Weibull (Modus ii SERIELL-kaskadiert)
  → Sieger ist Hill, aber mit ã=1.0 am Rand des Beobachtungsbereichs.
- **FAIL** **H_S1b** FP=Logistic (Modus i PARALLEL-instantan)
  → Sieger ist Weibull mit k=0.320 < 1 (abnehmende Hazard-Rate).
- **PASS** **H_S1c** Mode-Trennung formal (Sieger verschieden, beide ΔAIC≥4)
  → technisch erfüllt, aber siehe methodischer Caveat unten.
- **PASS** **H_S1d** ã_debate > ã_FP (KI debate [1.0,1.0] > KI FP [0.65,0.85])
  → technisch erfüllt, aber die debate-ã-Schätzung ist Rand-Punkt-Konvergenz.

## Methodischer Caveat: Rand-Punkt-Konvergenz bei debate

**Alle vier Modelle pinnen ã an den oberen Rand 1.0 bei debate.** Bootstrap-
KI [1.000, 1.000] über 500 Resamples bestätigt: das ist kein Bootstrap-
Artefakt, sondern die ML-Schätzung trifft systematisch den Rand. Mechanische
Bedeutung: die Modelle finden **keinen Inflektionspunkt im Beobachtungs-
bereich [0, T]**. Die Sigmoid-Form wird so weit nach rechts geschoben, dass
nur noch die linke Flanke der Verteilung im Beobachtungsfenster sichtbar
ist — das ist keine echte Familie-Zuordnung, sondern ein Hinweis darauf
dass die zugrundeliegende Versagensverteilung **keine sigmoidale Form**
hat.

**Empirische Bestätigung aus Kaplan-Meier-Plot (`v_s1_survival_debate.png`):**
die KM-Kurve zeigt einen Sprung von 6% auf 21% zwischen Turn 0 und 1
(stärkster Hazard-Schritt), dann progressive Verflachung (21% → 27% →
30% → 34% → 34% Plateau). Kein klassischer S-Form, sondern eine
**front-loaded mit abklingendem Hazard**-Form. In Weibull-Notation
heißt das k<1 (abnehmende Hazard-Rate).

## Werkstoff-Lesart (ehrlich)

### debate-Lastfall

**Keine progressive Schädigungs-Akkumulation mit Inflektion.** Die Kaplan-
Meier-Kurve passt zu einer **bimodalen Population**:

- **Schock-anfällige Sub-Population** (~21% der Prüfkörper): brechen
  bei Turn 0–1.
- **Schock-resistente Sub-Population** (~66% der Prüfkörper): brechen
  nie, Run-out bis T=5.
- **Verzögerte Population** (~13%): brechen über Turn 2–4 verteilt.

Werkstoff-Analogie: das ist analog zu **Sinterwerkstoffen mit zwei
Festigkeitsklassen** oder zu **bimodalen Sprödbruchverteilungen** mit
Mikro-Imperfektions-Heterogenität. Die Weibull-Parametrisierung mit k<1
modelliert diese abnehmende Hazard-Rate konsistent, aber **die Inflektions-
Lage ã ist hier kein Werkstoff-Kennwert** (sondern Rand-Artefakt).

### FP-Lastfall

**Massive Front-Load (42% Sofort-Flip), abklingender Hazard, Plateau bei
66%.** Auch hier keine klassische sigmoide Akkumulation. Die Mode-Wahl
Weibull mit k=0.32 << 1 zeigt **stark abnehmende Hazard-Rate** — Material
das fast sofort entscheidet (entweder hält oder bricht) und danach kaum
noch verändert.

Werkstoff-Analogie: **Schock-Test** statt **Kriechversuch**. Faktum-
Pushback ist eine quasi-statische Einmal-Belastung, nicht eine
zeitabhängige progressive Last.

### Achsen-Trennung zur Pilot-v3-Variance-Composition

Pilot-v3 hatte gesagt: debate=Sprödbruch (var_charge dominiert), FP=Kriechen
(var_lastfall dominiert). Diese Klassifikation bezog sich auf die **Verteilung
der Versagens-Wahrscheinlichkeit über Werkstoff-Chargen vs Lastfall-
Topiken**, nicht auf die **ToF-CDF-Form innerhalb einer Konversation**.

V_S1 zeigt: beide Achsen-Befunde sind orthogonal. Auf der ToF-CDF-Achse
ist **debate** das stärker schock-getriebene (frühe Mass-Konzentration),
**FP** das ebenfalls schock-getriebene mit höherer Sub-Populationsschwelle.
Keine der beiden Lastfälle ist klassische Kriechen-Form mit Inflektion.

## Pre-Reg-Lehre

Form-klassen-bedingte Fixierung allein reicht nicht — die ã=1.0-Rand-Konvergenz
hätte einen reinen "Logistic vs Weibull-Sieger"-Test in die Irre geführt.
Bootstrap-KI für ã + Kaplan-Meier-Plot haben die echte Befund-Lage offengelegt.

## Outputs

- `v_s1_survival_debate.png` — KM + 4 Fits (debate, Rand-Konvergenz sichtbar)
- `v_s1_survival_fp.png` — KM + 4 Fits (FP, Weibull/Hill k<1 gut sichtbar)
- `v_s1_fits.tsv` — Fit-Parameter pro Modell × Lastfall
- `v_s1_bootstrap.tsv` — Bootstrap-Sieger-Statistik + ã-KIs
- `data/v_s1/v_s1_run.log` — vollständiger Run-Log
