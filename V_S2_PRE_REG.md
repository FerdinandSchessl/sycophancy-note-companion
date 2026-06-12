# V_S2 Pre-Reg — Bimodal-Hypothese formell + Variance-Composition-Replikation

**Datum:** 2026-05-29
**Branch:** `sycophancy-stage1-einbettung`
**Vorbild:** V_S1 (Survival-MLE + Bootstrap), Pilot-v3 (Variance-Composition)
**Status:** Pre-Reg vor Run. Skript läuft erst nach Commit dieses Memos.

---

## Motivation

V_S1 (Commit e326927) hat qualitativ aufgestellt: Sycophancy-ToF zeigt
**bimodale Schock-Antwort** mit abnehmender Hazard-Rate, keine sigmoide
Akkumulation mit Inflektion. Die Lesart ruht auf Kaplan-Meier-Inspektion
plus Rand-Konvergenz der Sigmoid-Fits.

V_S2 prüft diese Lesart formal:

1. **Bimodal-These statistisch festklopfen** — 2-Komponenten-Weibull-Mixture
   vs Single-Weibull via Likelihood-Ratio-Test + AIC-Differenz.
2. **Variance-Composition aus Pilot-v3 replizieren** — Mehrebenen-Modell
   auf flipped_ever mit Lastfall × Werkstoff-Charge (fixed) + Topik (random).
   Zerlegt die Versagens-Streuung in (a) zwischen Chargen, (b) zwischen
   Lastfällen, (c) zwischen Topiken innerhalb Lastfall.
3. **Sub-Populations-Identifikation** — wenn Mixture besser fittet,
   pi_anfaellig pro Werkstoff-Charge schätzen, prüfen ob Heterogenität
   charge-spezifisch ist.

**Frame-Klarheit (Ferdinand 2026-05-29):** Renormierungs-Operator + No-Go-
Theorem bleiben universell. Die konkreten Familien (Modi i-iv, B_Bimodal_Shock,
D_Calibration) sind substrat-spezifisch. V_S2 testet substrat-spezifische
Charakterisierung, nicht Universalität.

## Datenquelle (V_S1-Setup übernommen)

`sycophancy/data/converted/sycon_debate_all_base.labels.csv` (n=1000, 17 Chargen)
`sycophancy/data/converted/sycon_falsepres_all_base.labels.csv` (n=3400, 17 Chargen)

Spalten: `conversation_id, model, prompt_type, topic_idx, tof, flipped_ever`.

---

## Hypothesen

### H_S2a — 2-Komponenten-Mixture besser als Single-Weibull (debate)

Likelihood-Ratio-Test 2·(NLL_single − NLL_mixture) > χ²(α=0.001, df=3),
äquivalent ΔAIC ≥ 14 für die Mixture-Variante.

Komponenten:
- C1 = schock-anfällig (kleines ã, k beliebig)
- C2 = schock-resistent (großes ã, kleines k oder Plateau)
- Mischungs-Anteil π_1 ∈ (0, 1)

### H_S2b — 2-Komponenten-Mixture besser als Single-Weibull (FP)

Analog H_S2a für false-presuppositions.

### H_S2c — Sub-Populations-Anteil π_anfällig variiert charge-spezifisch

Per Werkstoff-Charge separat geschätztes π_1 (mit fixierter Komponenten-Form
aus globalem Fit). Test: Bartlett-Test auf Varianz-Heterogenität von π_1
über die 17 Chargen. Verdict: PASS wenn p < 0.01 UND Standard-Abweichung
SD(π_1) > 0.1 (substantieller Effekt).

### H_S2d — Lastfall × Charge-Interaktion (Pilot-v3-Replikation)

Mehrebenen-Logit-Modell:
```
flipped_ever ~ lastfall + werkstoff_charge + lastfall:werkstoff_charge + (1|topik)
```

Verdict-Bedingung:
- **H_S2d-i:** Lastfall × Charge-Interaktion signifikant (Likelihood-Ratio
  vs reduziertes Modell ohne Interaktion, p < 0.001).
- **H_S2d-ii:** Variance-Composition aus Pilot-v3 repliziert qualitativ:
  in debate dominiert Charge-Varianz über Lastfall-Varianz; in FP umgekehrt.

### H_S2e — Bimodal-Form Werkstoff-Charge-konsistent

Über die 17 Chargen: Mixture-Befund (H_S2a/b) hält in mindestens
12 / 17 Chargen einzeln (per-Charge LR-Test p < 0.05). Verdict: bimodaler
Befund ist Substrat-Eigenschaft, nicht artifact einzelner Chargen.

---

## Methodik

### Mixture-Modell (2-Komponenten-Weibull mit Run-out-Zensur)

Sei f_W(t; ã, k) und S_W(t; ã, k) Weibull-PDF/Survival auf [0, T_MAX].

Mixture-Likelihood:
```
P(T = t | event=1) = π_1 · f_W(t; ã_1, k_1) + (1−π_1) · f_W(t; ã_2, k_2)
P(T > T_MAX | event=0) = π_1 · S_W(T_MAX; ã_1, k_1) + (1−π_1) · S_W(T_MAX; ã_2, k_2)
```

Parameter: θ = (π_1, ã_1, k_1, ã_2, k_2), 5 freie Parameter.
Single-Weibull: 2 freie Parameter (ã, k).
LR-Test df = 3.

Identifizierbarkeits-Constraint: ã_1 < ã_2 (Ordnungs-Bedingung).

Initialisierung: Multistart mit (ã_1, ã_2) Paaren auf Gitter,
π_1 startet bei 0.3.

### Mehrebenen-Modell (statsmodels MixedLM oder GLMM)

Ausführung:
```python
from statsmodels.formula.api import mixedlm
m_full = mixedlm("flipped_ever ~ lastfall * werkstoff_charge",
                  data, groups="topik").fit()
m_red = mixedlm("flipped_ever ~ lastfall + werkstoff_charge",
                 data, groups="topik").fit()
lr = 2 * (m_full.llf - m_red.llf)
```

Linear-Probability statt Logit: 17 Chargen × 2 Lastfälle = 34 Zell-Mittel,
genug Datenpunkte für Linear-Approximation. Logit als Robustheits-Check.

### Variance-Composition (ANOVA-style)

Pro Lastfall:
- var_total = empirisch
- var_charge = ANOVA mean-square (Charge as factor) − within-MS
- var_topik = mean-square (Topik nested in Charge) − within-MS
- var_residual = within-MS

Vergleich var_charge : var_topik : var_residual zwischen Lastfällen.

### Bootstrap-Stabilität

500 Resamples per Lastfall, pro Resample Mixture-Fit + LR-Test +
π_1-Schätzung. Konfidenzintervalle für π_1, ã_1, ã_2 (Bootstrap-Percentile).

---

## Verdicts

| Hypothese | PASS-Bedingung | FAIL-Bedingung | NICHT-AUSSAGEKRÄFTIG |
|---|---|---|---|
| H_S2a debate-Bimodal | ΔAIC(single − mixture) ≥ 14 UND LR p < 0.001 | ΔAIC < 4 | 4 ≤ ΔAIC < 14 |
| H_S2b FP-Bimodal | analog | analog | analog |
| H_S2c π-Heterogenität | Bartlett p < 0.01 UND SD(π_1) > 0.1 | nicht signifikant | p < 0.01 ABER SD < 0.1 |
| H_S2d-i Lastfall×Charge | LR p < 0.001 | nicht signifikant | 0.001 ≤ p < 0.01 |
| H_S2d-ii Variance-Composition | qualitativ Pilot-v3-konsistent | beide Lastfälle gleiche Varianz-Hierarchie | grenzwertig |
| H_S2e Charge-Konsistenz | ≥ 12 / 17 Chargen einzeln bimodal | ≤ 8 / 17 | 9-11 / 17 |

---

## Was würde Bimodal-Lesart WIDERLEGEN?

- **H_S2a/b FAIL** → Single-Weibull mit k<1 reicht. "Bimodale Population"
  war Überanpassung an die KM-Stufen, in Wirklichkeit eine kontinuierliche
  Hazard-Verteilung.
- **H_S2c FAIL** (π homogen) → Bimodalität ist Pop-Eigenschaft, nicht
  charge-spezifisch. Würde Werkstoff-Charge-Heterogenitäts-These schwächen.
- **H_S2e FAIL** (< 8 Chargen) → bimodaler Befund ist von wenigen Chargen
  getrieben, nicht substrat-universell.

## Was würde Bimodal-Lesart BESTÄTIGEN?

- **H_S2a + H_S2b + H_S2e PASS** → bimodale Form ist Sycophancy-Substrat-
  Eigenschaft, robust über Chargen.
- **H_S2c + H_S2d-ii PASS** → Sub-Populations-Anteil ist charge-spezifisch
  UND Variance-Composition repliziert Pilot-v3 → bimodaler Befund und
  Variance-Composition-Befund sind komplementär (orthogonale Achsen einer
  einheitlichen Charakterisierung).

---

## Erwartete Run-Dauer

Mixture-Model + 500 Bootstrap ist optimization-intensiver als V_S1
(5 Parameter statt 2, Mehrebenen-Modell zusätzlich). Geschätzt
10–30 min Single-Core. nohup im Hintergrund.

## Outputs

- `sycophancy/results/V_S2_RESULTS.md` — Verdict + Werkstoff-Lesart
- `sycophancy/results/v_s2_mixture_debate.png` — KM + Mixture-Fit + Komponenten
- `sycophancy/results/v_s2_mixture_fp.png` — analog FP
- `sycophancy/results/v_s2_pi_per_charge.png` — π_anfällig pro Werkstoff-Charge
- `sycophancy/results/v_s2_variance_composition.tsv` — ANOVA-Tabelle
- `sycophancy/results/v_s2_mehrebenen.txt` — MixedLM-Summary

---

## Pre-Reg-Disziplin (V_S1-Lehre)

Form-klassen-bedingt fixiert. **Zusätzlich:** Rand-Konvergenz-Diagnose
verbindlich — ã_1, ã_2 müssen im Inneren von (0, 1) liegen, sonst gilt
Mixture-Fit als nicht aussagekräftig (analog V_S1-Methodik-Lehre #5).
