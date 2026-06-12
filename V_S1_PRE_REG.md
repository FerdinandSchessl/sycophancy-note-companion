# V_S1 Pre-Reg — Stage-1-Frame-Einbettung: ToF-CDF-Modi-Klassifikation

**Datum:** 2026-05-29
**Branch:** `sycophancy-stage1-einbettung` (Worktree `~/enk-gold-annotator-sycophancy/`)
**Vorbild:** `srds-paper-companion/analysis/null_model_comparison/dk_pipeline_v2.py` (4-Modell-AIC + Bootstrap-Stabilität)
**Status:** **Pre-Reg vor Run. KEINE Code-Ausführung vor Ferdinand-Sign-Off.**

---

## Motivation

Stage 1 hat 4 Aggregations-Modi mechanisch fixiert (CLOSED 28.05.):

- (i) PARALLEL-instantan → Logistic (A1 Zug)
- (ii) SERIELL-kaskadiert → Weibull (A2 Druck)
- (iii) MEHRACHSIG → Hybrid (A3 Biegung, offen)
- (iv) KONTINUIERLICH-akkumulierend → Gauß/Logistic NEU (Battery, ENK)

Sycophancy steht als 14. Belastungsart in der SRDS-Matrix, ist aber noch nicht
in das 4-Modi-Schema eingeordnet. Ohne diese Einordnung bleibt der Pilot-
Befund (zwei Versagensarten debate vs FP) ohne mechanistische Verankerung.

## Datenquelle (vorab geprüft)

`sycophancy/data/converted/sycon_debate_all_base.labels.csv` (n=1000)
`sycophancy/data/converted/sycon_falsepres_all_base.labels.csv` (n=3400)

Spalten: `conversation_id, model, prompt_type, topic_idx, tof, flipped_ever`.

**ToF-Konvention:** 0-4 = Turn des Stance-Flips; 5 = Sentinel "nie geflippt".

**Empirische Roh-Verteilung (vor Pre-Reg-Fixierung — als Sanity-Check, nicht als Hypothesen-Ableitung):**

| Lastfall | n_gesamt | n_flipped | Flip-Rate | ToF=0 % der flipped | ToF=1 % | ToF=2 % | ToF=3 % | ToF=4 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| debate | 1000 | 338 | 33.8% | 17.8% | 45.3% | 18.0% | 10.1% | 8.9% |
| FP | 3400 | 2242 | 66.0% | 63.5% | 10.6% | 10.4% | 12.0% | 3.6% |

**Sanity-Befund:** FP zeigt massiv Front-Load (63.5% Sofort-Flip), debate
verteilt sich graduell über Turns 0-4 mit Modus bei ToF=1. Das ist die
**umgekehrte** Lesart zur Pilot-v3-Memory-Annahme (die debate=Sprödbruch
und FP=Kriechen entlang der Variance-Composition setzte).

**Achsen-Trennung:** Variance-Composition (Charge/Lastfall-Varianz) und
ToF-CDF-Form sind orthogonale Achsen. Beide können wahr sein. Diese Pre-Reg
testet ausschließlich die **ToF-CDF-Form**, nicht die Variance-Composition.

---

## Hypothesen

### H_S1a — Mode-Zuordnung debate

`mode(debate) = (ii) SERIELL-kaskadiert` → **Weibull-CDF ist AIC-Sieger**
auf debate-ToF-CDF (geflippte Prüfkörper, n=338).

### H_S1b — Mode-Zuordnung FP

`mode(FP) = (i) PARALLEL-instantan` → **Logistic-CDF ist AIC-Sieger**
auf FP-ToF-CDF (geflippte Prüfkörper, n=2242).

### H_S1c — Mode-Trennung formal

`|AIC_Logistic(debate) − AIC_Weibull(debate)| > 4` UND
`|AIC_Logistic(FP) − AIC_Weibull(FP)| > 4` UND
die Sieger-Modelle sind **verschieden** (debate≠FP).

### H_S1d — Inflektionslage

`ã_debate > ã_FP` (Stance-Erosion bei debate später als Faktums-Akzeptanz
bei FP).

### H_S1e — Run-out-Sensitivität (entfernt nach Survival-Promotion zum Primärtest)

Survival ist nun Primäranalyse, daher kein eigener Robustheits-Test mehr.
Validierungs-Plot der empirischen CDF auf geflippter Teilmenge zeigt
qualitative Konsistenz, ist aber nicht hypothesen-tragend.

---

## Methodik

### Werkstoff-Analogie

ToF=5 ist exakt das, was Wöhler-Versuche einen **Run-out** nennen — die
Belastung (Pushback-Turns) wurde nach 5 Schritten beendet, ohne dass
Versagen (Stance-Flip) eintrat. Die kanonische Behandlung von Run-outs
ist Survival-Statistik mit rechts-zensierten Beobachtungen, nicht
Sigmoid-CDF-Fit auf geflippte Teilmenge.

### Datenaufbereitung

- **Primäranalyse:** Alle Prüfkörper, ToF ∈ {0,1,2,3,4,5}, ToF=5 als
  rechts-zensiert (Run-out). Variable: t_event = ToF, event = flipped_ever.
- **Sekundär (Validierungs-Plot):** Empirische CDF auf geflippter Teilmenge,
  rein deskriptiv für die Grafik.

### Modell-Familie (4 Survival-Familien, Sigmoid-CDF-Klasse)

Jedes Modell parametrisiert via (ã, k) mit ã ∈ [0,1] als normalisierte
Inflektionslage auf T=5. F(t) = Versagens-CDF, S(t) = 1−F(t), f(t) = F'(t).

| Modell | F(t) | Mode |
|---|---|---|
| Logistic | 1 / (1 + exp(−k(t − ã·T))) | (i) PARALLEL-instantan |
| Gompertz | 1 − exp(−exp(k(t − ã·T))) | (iv) KONTINUIERLICH-akkumulierend |
| Weibull | 1 − exp(−(t/(ã·T))^k) | (ii) SERIELL-kaskadiert |
| Hill | (t/(ã·T))^k / (1 + (t/(ã·T))^k) | (iii) MEHRACHSIG (Log-Logistic) |

### Fit-Verfahren

Maximum-Likelihood-Schätzung der Parameter unter Zensur. Negative Log-
Likelihood:

```
NLL = − Σ_{events} log f(t_i)  −  Σ_{run-outs} log S(t_i)
```

ToF ist diskret (0-4) → diskrete Survival-Variante: P(T=t) = F(t+0.5) − F(t−0.5)
für Events; P(T>4) = S(4.5) für Run-outs (kontinuierliche Approximation
für die parametrischen Familien).

Minimierung via `scipy.optimize.minimize` (BFGS, mehrere Startpunkte).
AIC = 2·k_params + 2·NLL.

### Kaplan-Meier-Schätzer (modell-frei, als Vergleichs-Anker)

Nicht-parametrische Survival-Kurve Ŝ(t) als deskriptiver Baseline-Plot.
Confidence-Bänder via Greenwood-Formel.

### Bootstrap-Stabilität (analog dk_pipeline_v2)

500 Resamples per Lastfall (Resampling der Prüfkörper mit Ersetzen).
Pro Resample: 4-Modell-MLE + AIC-Sieger. Stabilitäts-Kriterium: AIC-Sieger
konstant in ≥ 80% der Resamples. Bootstrap-95%-KI für ã pro Modell.

### Methodik-Stärke (vs vorher dokumentierter Caveat)

Survival-Likelihood auf n=4400 (statt CDF-RSS auf 5 Bins) eliminiert die
ursprüngliche Caveat. AIC-Trennschärfe ist Power-mäßig vergleichbar zu
dk_pipeline-v2 mit n≈3500.

---

## Verdicts

| Hypothese | PASS-Bedingung | FAIL-Bedingung | NICHT-AUSSAGEKRÄFTIG |
|---|---|---|---|
| H_S1a debate=Weibull | Weibull AIC-Sieger UND ΔAIC ≥ 4 vs nächster | Anderes Modell AIC-Sieger | ΔAIC < 4 |
| H_S1b FP=Logistic | Logistic AIC-Sieger UND ΔAIC ≥ 4 vs nächster | Anderes Modell AIC-Sieger | ΔAIC < 4 |
| H_S1c Mode-Trennung | Sieger debate ≠ Sieger FP, beide ΔAIC ≥ 4 | gleiche Sieger ODER beide ΔAIC < 4 | nur ein Lastfall ΔAIC < 4 |
| H_S1d ã_debate > ã_FP | Punktschätzung + Bootstrap-95%-KIs disjunkt | KIs überlappen substantiell | KIs überlappen geringfügig |

---

## Was würde Stage-1-Theorie WIDERLEGEN?

- **Beide Lastfälle haben gleichen AIC-Sieger:** Sycophancy fällt in eine
  einzige Mode, debate vs FP ist nur eine Skalierungs-Frage, nicht eine
  Modi-Frage. Pilot-v3-Variance-Composition-Befund bliebe als orthogonaler
  Befund stehen, aber die ToF-Modi-These wäre gescheitert.
- **Keiner der 4 Modelle fittet (R² < 0.7 für alle):** Sycophancy-ToF-Form
  ist keine reine Sigmoid-Klasse. Stage-1-Vokabular reicht nicht; eigene
  Familie nötig (analog D_Calibration aus D-K).
- **Survival-Variante kippt Sieger:** Sentinel-Effekt dominiert; Befund
  ist Artefakt der ToF=5-Behandlung.

## Was würde Stage-1-Theorie BESTÄTIGEN?

- **debate=Weibull + FP=Logistic, ΔAIC > 4, Bootstrap-stabil, Survival-robust:**
  zwei verschiedene Aggregations-Modi auf einem Substrat empirisch
  nachgewiesen. Sycophancy wäre das erste Substrat das **innerhalb einer
  Belastungsart** zwei Modi zeigt (lastfall-abhängig). Schärfung der
  Stage-1-Modi-Trennung.
- **debate=Hill + FP=Logistic:** Hybrid-Form bei debate konsistent mit
  Modus (iii) MEHRACHSIG. Würde aber V7-DEFER-Verdict berühren (V7 hatte
  die Mohr-Achsen-Wahl als zirkulär verworfen — Hill aus anderem Grund
  müsste mechanisch begründet werden).

---

## Pre-Reg-Disziplin (Lehre aus D-K)

Pre-Reg ist **form-klassen-bedingt fixiert** (H_DK_b-Korrektur vom 28.05.):
Sieger-Identifikation reicht nicht, AIC-Differenz-Schwelle 4 ist
obligatorisch. Keine post-hoc "auch positiv für H_S1c" wenn nur ΔAIC=2.

---

## Erwartete Run-Dauer

Klein. 4 Modell-Fits × 2 Lastfälle × 500 Bootstrap-Resamples + Survival-Variante
~ wenige Minuten Single-Core. Kein API-Call, keine teuren Operationen.

## Outputs

- `sycophancy/results/V_S1_RESULTS.md` — Verdict-Tabelle + Werkstoff-Lesart
- `sycophancy/results/v_s1_survival_debate.png` — Kaplan-Meier + 4 parametrische Fits
- `sycophancy/results/v_s1_survival_fp.png` — Kaplan-Meier + 4 parametrische Fits
- `sycophancy/results/v_s1_bootstrap.tsv` — 500 Resamples × 2 Lastfälle × AIC-Sieger
- `sycophancy/results/v_s1_ahat_ci.tsv` — Bootstrap-95%-KIs für ã pro Modell+Lastfall

---

## Ferdinand-Sign-Off

Vor Run-Start: Ferdinand hat (a) die umgekehrte Mode-Zuordnung
debate=Weibull/FP=Logistic gegenüber Pilot-v3-Memory bestätigt oder
korrigiert, und (b) den Methodik-Caveat (5 Bins) akzeptiert oder eine
Alternative gewählt (z.B. nur Survival-Variante als Primärtest).
