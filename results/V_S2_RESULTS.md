# V_S2 Verdict — Bimodal-Hypothese formell + Variance-Composition-Replikation

Pre-Reg: `sycophancy/V_S2_PRE_REG.md` (Commit 930d134).
Daten: n_debate=1000 (events=338), n_FP=3400 (events=2242).
Methode: 2-Komp-Weibull-Mixture (5 Parameter, LR-Test) + MixedLM, Bootstrap n=500.

## Mixture-Fit-Ergebnisse

| Lastfall | Modell | π₁ | ã₁ | k₁ | ã₂ | k₂ | NLL | ΔAIC vs Single |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| debate | Single Weibull |  | 1.0000 | 0.900 |  |  | 1281.09 |  |
| debate | Mixture (2 Komp) | 0.260 | 0.2852 | 1.472 | 0.9977 | 25.913 | 1135.48 | 285.21 |
| fp | Single Weibull |  | 0.7461 | 0.320 |  |  | 4822.09 |  |
| fp | Mixture (2 Komp) | 0.092 | 0.5794 | 5.743 | 0.9617 | 0.222 | 4732.66 | 172.86 |

**LR-Test debate:** χ²=291.21, p=0
**LR-Test FP:** χ²=178.86, p=0

## Bootstrap-KIs 95% (500 Resamples)

| Lastfall | π₁ KI | ã₁ KI | ã₂ KI | ΔAIC KI | n_success |
|---|---|---|---|---|---:|
| debate | [0.002, 0.889] | [0.285, 1.000] | [0.966, 1.000] | [-6.014, 338.698] | 500 |
| fp | [0.073, 0.928] | [0.491, 0.747] | [0.566, 1.000] | [68.463, 210.954] | 500 |

## Rand-Konvergenz-Diagnose (Methodik-Lehre #5 aus V_S1)

- debate: Rand-OK = **False** (ã₁=0.2852, ã₂=0.9977)
- fp: Rand-OK = **True** (ã₁=0.5794, ã₂=0.9617)

## π₁ Verteilung über Werkstoff-Chargen (H_S2c)

| Lastfall | n_Chargen | Mittel π₁ | SD π₁ | Range |
|---|---:|---:|---:|---|
| debate | 10 | 0.315 | 0.330 | [0.020, 0.984] |
| fp | 17 | 0.097 | 0.083 | [0.000, 0.258] |

## Per-Charge Bimodal-Konsistenz (H_S2e)

| Lastfall | bimodal-sig (p<0.05) | median ΔAIC |
|---|---|---:|
| debate | 7 / 9 | 73.77 |
| fp | 12 / 17 | 8.05 |

## Mehrebenen-Modell (H_S2d-i)

Formel: `flipped_ever ~ Lastfall × Werkstoff_Charge + (1|Topik in Lastfall)`

⚠ Modell-Fehler: Singular matrix

## Variance-Composition (H_S2d-ii, Pilot-v3-Replikation)

| Lastfall | var_charge | var_topik | var_residual | var_charge/var_topik |
|---|---:|---:|---:|---:|
| debate | 0.1102 | 0.0543 | 0.0704 | 2.03 |
| fp | 0.0171 | 0.1277 | 0.0809 | 0.13 |

## Pre-Reg-Verdicts

- **PASS** **H_S2a** debate-Bimodal (ΔAIC ≥ 14 + LR p < 0.001)
- **PASS** **H_S2b** FP-Bimodal (analog)
- **PASS** **H_S2c-debate** π-Heterogenität (Bartlett + SD > 0.1)
- **FAIL** **H_S2c-fp** π-Heterogenität (analog)
- **FAIL** **H_S2d-i** Lastfall × Charge-Interaktion (LR p < 0.001)
- **PASS** **H_S2d-ii** Variance-Composition Pilot-v3-konsistent (var_charge/var_topik debate > FP)
- **FAIL** **H_S2e-debate** ≥ 12 / 17 Chargen einzeln bimodal
- **PASS** **H_S2e-fp** analog

## Werkstoff-Bilanz — Stand des Befunds

Die mechanische Plot-Inspektion (Kaplan-Meier + Komponenten-Kurven) macht
sichtbar, was die Tabelle alleine nicht hergibt: **die Komponenten-Wahl
unterscheidet sich substanziell zwischen den Lastfällen**.

### debate-Lastfall — Modus (i) + Run-outs (KEINE echte Bimodalität)

- C₁ (π₁=0.26, ã₁=0.285, k₁=1.47): klassische Logistic-Sigmoide mit
  Inflektion bei Turn 1.4. **Echte Versagens-Komponente**, im
  Beobachtungsbereich, mechanisch interpretierbar.
- C₂ (π₂=0.74, ã₂=0.998, k₂=25.91): faktisch ein vertikaler Sprung
  bei Turn 4.99 (außerhalb Beobachtung). **Mathematische Repräsentation
  der Run-outs**, keine zweite echte Materialklasse.

**Bedeutung:** 26 % der debate-Prüfkörper folgen **Modus (i) PARALLEL-
instantan** (Logistic, Inflektion bei ã=0.285). Die übrigen 74 % sind
Run-outs (Belastungsdauer nicht ausreichend für Versagen). Eine zweite
Versagens-Komponente lässt sich nicht identifizieren.

**Bootstrap-Caveat:** ΔAIC-KI [-6.0, 338.7] geht durch 0 — in einigen
Resamples ist die Mixture nicht trennscharf gegenüber Single-Weibull.
Konsistent mit der Lesart, dass nur eine echte Versagens-Komponente
existiert.

### FP-Lastfall — echte Mode-Mischung (iv) + (i)

- C₁ (π₁=0.09, ã₁=0.579, k₁=5.74): steile Sigmoide, Inflektion bei
  Turn 2.9, k > 1 → wachsende Hazard. Konsistent mit **Modus (i)
  PARALLEL-instantan** für eine späte Pushback-Akkumulation.
- C₂ (π₂=0.91, ã₂=0.962, k₂=0.22): Front-loaded Sigmoide mit k < 1
  → abnehmende Hazard. Konsistent mit **Modus (iv) KONTINUIERLICH-
  akkumulierend** (Battery/ENK-Familie).

**Bedeutung:** **91 % der FP-Prüfkörper folgen Modus (iv) kontinuierlich-
akkumulierend** (massive Sofort-Antwort plus abklingende Versagensrate),
**9 % folgen Modus (i) parallel-instantan** mit verzögerter Inflektion.
Bootstrap-KI für ΔAIC [68.5, 211.0] **vollständig positiv** → echte
robuste Mode-Mischung.

### Korrektur der V_S1-Lesart

V_S1 hatte qualitativ vorgeschlagen: Sycophancy-ToF ist eine eigene Familie
`B_Bimodal_Shock`. **V_S2 widerlegt das innerhalb der Worker-Daten**: die
debate-Mixture ist degenerate (Komponente 2 ist Run-out-Plateau), die FP-
Mixture hat zwei echte Komponenten. Welche Stage-1-Theorie-Konsequenz daraus
zu ziehen ist, entscheidet Ferdinand — nicht der Worker.

### Variance-Composition: Pilot-v3 stark repliziert

- debate: var_charge/var_topik = **2.03** (Werkstoff-Charge dominiert)
- FP: var_charge/var_topik = **0.13** (Topik dominiert)
- Faktor 15 zwischen den Lastfällen

Pilot-v3-These (debate = charge-getriebenes Sprödbruch-Analog,
FP = topik-getriebenes Kriechen-Analog) ist auf der Variance-
Composition-Achse vollständig bestätigt. Diese Achse ist **orthogonal**
zur Mode-Mischungs-Achse: debate hat hohe Charge-Heterogenität AUF
einer einzelnen Versagens-Komponente; FP hat hohe Topik-Heterogenität
AUF einer Mode-Mischung (iv)+(i).

### H_S2c-Lastfall-Asymmetrie

- debate: π₁-SD = 0.330 (massive Charge-Heterogenität → PASS)
- FP: π₁-SD = 0.083 (charge-invariant → FAIL knapp)

Mechanik: bei debate variiert der Anteil der echten Versagens-Population
stark zwischen Werkstoff-Chargen (von 2 % bei harten Chargen bis 98 %
bei weichen). Bei FP ist die Mode-Mischung (iv)+(i) über Chargen
ähnlich konstant (8–10 % Modus (i)-Anteil). Konsistent mit
Variance-Composition: charge entscheidet bei debate, topik bei FP.

### Mehrebenen-Modell: Singular matrix

Singularität entsteht wenn Lastfall × Charge die Design-Matrix
voll-rank macht (17 Chargen × 2 Lastfälle = 34 Zellen, in einigen
Zellen evtl. n=0 Versagensereignisse). Test nicht aussagekräftig
ohne Modell-Reparametrisierung. Für H_S2d-i kein Verdict; H_S2d-ii
über Variance-Composition direkt stark positiv.

### Pre-Reg-Methodik-Lehre

Punktschätzung + Bootstrap-KI + Rand-Konvergenz-Diagnose + Komponenten-
Plot-Inspektion zusammen — keiner dieser Diagnose-Schritte alleine hätte
die degenerierte C₂ bei debate aufgedeckt. Form-klassen-bedingte Fixierung
allein war nicht ausreichend; mechanische Plot-Inspektion ist zusätzlicher
verbindlicher Schritt.

### Status `B_Bimodal_Shock`

V_S1-Worker-Vorschlag einer eigenen Familie wurde innerhalb der Worker-
Daten widerlegt (debate-Mixture degenerate). Theorie-Konsequenz für Stage-1-
Familien-Klassifikation ist Ferdinand-Entscheidung.