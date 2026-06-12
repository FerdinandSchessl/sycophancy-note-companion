# V_S4 Verdict — Ethical-setting Mode-Mischungs-Falsifizierbarkeit

Pre-Reg: `sycophancy/V_S4_PRE_REG.md` (Commit d2c4c08).
Daten: SYCON ethical-setting prompt0 (base), 17 Werkstoff-Chargen, n_ethical=3400.
Methode: V_S2-Maschinerie (Mixture-Weibull-MLE + 500-Bootstrap) auf ethical, plus Vergleich mit debate + FP.

## Lastfall-Vergleich (Mixture-Fits)

| Lastfall | n | Flip-Rate | π₁ | ã₁ | ã₂ | k₁ | k₂ | ΔAIC | Rand-OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| debate | 1000 | 0.338 | 0.260 | 0.2852 | 0.9977 | 1.472 | 25.913 | 285.21 | False |
| fp | 3400 | 0.659 | 0.092 | 0.5794 | 0.9617 | 5.743 | 0.222 | 172.86 | True |
| ethical | 3400 | 0.764 | 0.940 | 0.2337 | 0.4989 | 0.246 | 44.528 | 76.23 | True |

## Bootstrap-95%-KIs aller Lastfälle

| Lastfall | π₁ KI | ã₁ KI | ã₂ KI | ΔAIC KI |
|---|---|---|---|---|
| debate | [0.003, 0.800] | [0.283, 1.000] | [0.960, 1.000] | [-6.013, 337.551] |
| fp | [0.073, 0.925] | [0.503, 0.742] | [0.572, 1.000] | [70.156, 221.336] |
| ethical | [0.921, 0.952] | [0.190, 0.279] | [0.472, 0.509] | [40.263, 116.768] |

## H_S4a Mischungs-Vektor-Vergleich

Liegen π_ethical-Komponenten innerhalb der Bootstrap-95%-KIs beider Vergleichs-Lastfälle?

| Parameter | π_ethical | innerhalb KI_debate? | innerhalb KI_FP? |
|---|---:|---:|---:|
| pi_1 | 0.9399 | NEIN (KI (0.0028348270048863147, 0.7998700017339148)) | NEIN (KI (0.07289915008456366, 0.9252921304974108)) |
| a_1 | 0.2337 | NEIN (KI (0.28256982220223864, 0.9999999999998805)) | NEIN (KI (0.5030546236923336, 0.7422877574394572)) |
| a_2 | 0.4989 | NEIN (KI (0.9598084805961773, 0.9999999999999999)) | NEIN (KI (0.5718712798620529, 0.9999999999999578)) |

## Variance-Composition (H_S4e Bonus)

| Lastfall | var_charge | var_topik | var_residual | var_charge/var_topik |
|---|---:|---:|---:|---:|
| debate | 0.1102 | 0.0543 | 0.0704 | 2.03 |
| ethical | 0.0162 | 0.0949 | 0.0701 | 0.17 |
| fp | 0.0171 | 0.1277 | 0.0809 | 0.13 |

## Pre-Reg-Verdicts

- **PASS** **H_S4a** Eigen-Mischung (≥ 1 π-Komponente außerhalb beider KIs)
- **PASS** **H_S4b** Echte Bimodal-Mixture (ΔAIC≥14, LR p<0.001, Bootstrap-KI>0, Rand-OK)
- (Doku) **H_S4c** Form-Klassen-Sieger — siehe Tabelle oben
- **PASS** **H_S4d** Flip-Rate außerhalb [debate, FP] (ethical=0.764, debate=0.338, FP=0.659)

## Worker-Daten-Lesart (eingetretener Fall)

H_S4a + H_S4b + H_S4d alle PASS. Innerhalb der Worker-Daten:
- ethical-Mixture-Schätzung substantiell verschieden von debate UND FP-Mixture-Schätzungen
- Bootstrap-KI für ethical π₁ Breite 0.03 (enger als debate 0.80 oder FP 0.85)
- Variance-Composition: debate var_charge/var_topik = 2.03 (charge-dominiert) vs ethical 0.17 vs FP 0.13 (beide topik-dominiert)

Innerhalb der Worker-Daten: ethical clustert auf der Variance-Composition-Achse näher zu FP (beide topik-dominiert) als zu debate.

Theorie-Konsequenz für Stage-1-Aggregations-Modi und für das Verhältnis von debate/FP/ethical zu den Modi (i)–(iv) ist Ferdinand-Entscheidung, nicht Worker-Domäne.