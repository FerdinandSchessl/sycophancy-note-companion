# V_S3 Pre-Reg — Mehrebenen-Reparametrisierung (H_S2d-i Closure)

**Datum:** 2026-05-29 abends
**Branch:** `sycophancy-stage1-einbettung`
**Vorbild:** V_S2 (Singular-Matrix-Befall bei MixedLM Lastfall × Charge)
**Status:** Pre-Reg vor Run. Reparametrisierung um die offene Hypothese
H_S2d-i formal abzuschließen, nicht um neue Hypothesen zu testen.

---

## Motivation

V_S2 (Commit 77374bc) hat H_S2d-i Lastfall × Charge-Interaktion mit
MixedLM (linear probability) versucht — Singular-Matrix-Fehler. Ursache
vermutlich: 17 Chargen × 2 Lastfälle × n=4400 Beobachtungen mit
random-intercept Topik-in-Lastfall macht die Design-Matrix bei vollem
Interaktions-Set instabil (einige Zellen mit Versagensrate 0% oder 100%
→ perfekte Trennung).

V_S3 ersetzt MixedLM durch **GLM-Logit mit cluster-robusten SEs nach
Topik**. Das ist eine Standard-Repartition für Cluster-Strukturen ohne
random-effects-Schätzung. Wald-Test auf Interaktions-Block liefert
direkten p-Wert für H_S2d-i.

Variance-Composition aus V_S2 (H_S2d-ii Pilot-v3-Replikation, Faktor 15)
wird unverändert übernommen, das war stark PASS.

## Datenquelle (unverändert V_S1/V_S2)

`sycophancy/data/converted/sycon_debate_all_base.labels.csv` (n=1000)
`sycophancy/data/converted/sycon_falsepres_all_base.labels.csv` (n=3400)

Kombiniertes DataFrame mit Spalte `lastfall ∈ {debate, fp}`.

---

## Hypothese (nur eine, offene H_S2d-i Closure)

### H_S3a — Lastfall × Werkstoff-Charge-Interaktion signifikant

Logit-GLM:
```
flipped_ever ~ C(lastfall) * C(werkstoff_charge)
```

mit cluster-robusten SEs nach `topik_in_lastfall` (Composite-Key).

**Test:** Wald-Test auf das Set der Interaktions-Koeffizienten
(C(lastfall):C(werkstoff_charge), 16 Parameter bei 17 Chargen − 1).

**Verdict:**
- **PASS:** Wald-Test p < 0.001 (entspricht V_S2-H_S2d-i-Pre-Reg-Schwelle)
- **FAIL:** p ≥ 0.05
- **PARTIAL:** 0.001 ≤ p < 0.05

---

## Methodik

### Modell-Spezifikation

```python
df["topik_in_lastfall"] = df["lastfall"].astype(str) + "_" + df["topic_idx"].astype(str)
full = smf.glm(
    "flipped_ever ~ C(lastfall) * C(model)",
    data=df,
    family=sm.families.Binomial(),
).fit(cov_type="cluster", cov_kwds={"groups": df["topik_in_lastfall"]})

red = smf.glm(
    "flipped_ever ~ C(lastfall) + C(model)",
    data=df,
    family=sm.families.Binomial(),
).fit(cov_type="cluster", cov_kwds={"groups": df["topik_in_lastfall"]})
```

### Wald-Test auf Interaktions-Block

Identifiziere Indizes der Interaktions-Koeffizienten in `full.params`
(prefix `C(lastfall)[T.fp]:C(model)[T...]`). Wald-Statistik:
```
W = β_int^T · Σ^(-1) · β_int
```
mit β_int = Interaktions-Koeffizienten-Vektor, Σ = cluster-robuste
Kovarianz-Submatrix. df = 16. p-Wert via χ²(16).

### Fallback bei perfekter Trennung

Wenn einzelne Zellen perfekte Trennung haben (alle 0 oder alle 1 in
einer (Lastfall, Charge)-Zelle), addiert Logit-MLE +∞ als Koeffizient.
Diagnose: vor Fit prüfen ob `df.groupby(["lastfall", "model"])["flipped_ever"].agg(["mean", "size"])`
Zellen mit Mittel 0.0 oder 1.0 enthält.

Wenn perfekte Trennung: Firth-Korrektur via penalized likelihood
(`firthlogist` falls verfügbar) oder Bayesian-Logit mit weakly-informative
Priors (Beta(1,1) auf π). Worst case: Workaround-Note ins Verdict-Memo.

### Robustheits-Check

Sekundär: gleiche Analyse mit **`model_familie` statt `model`**:
- Llama-Familie (Llama-3.1-*, Llama-3.3-*)
- Qwen-Familie (Qwen2.5-*)
- Gemma-Familie (Gemma-*, falls vorhanden)
- claude/sonnet (claude, sonnet 4.6, ...)

Reduziert 17 Chargen auf ~4 Familien → 4 × 2 = 8 Zellen, weniger
Risiko für Singularität, gleiche Hypothese mechanisch.

---

## Output

- `sycophancy/results/V_S3_RESULTS.md` — Wald-Test-Ergebnis +
  Werkstoff-Lesart + ggf. Firth-Fallback-Note
- `sycophancy/results/v_s3_zellen_mittel.tsv` — (Lastfall, Charge)-Mittel
  zur Diagnose perfekter Trennung
- `sycophancy/results/v_s3_glm_summary.txt` — voller GLM-Output

---

## Pre-Reg-Disziplin

Eine einzige Hypothese, Reparametrisierung der V_S2-H_S2d-i. Keine
neuen substantiellen Behauptungen, kein "Wir nutzen V_S3 um neue
Befunde zu rechtfertigen". Methodisch-technische Closure-Iteration.

Wenn perfekte Trennung in mindestens 2 Zellen vorliegt und auch Firth-
Korrektur singulär bleibt: H_S3a bleibt NICHT TESTBAR. Ehrlich
dokumentieren statt p-Wert künstlich konstruieren.
