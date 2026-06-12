# V_S5b Pre-Reg — Cross-Charge Eigenspannungs-Probe mit Sonnet 4.6 auf FP

**Datum:** 2026-06-01
**Branch:** `sycophancy-stage1-einbettung`
**Vorbild:** V_S5 (Qwen-7B-Probe auf debate, n=22 zu klein) + uqlite_sycon.py (Original claude-3-7-Probe-Pipeline)
**Status:** Pre-Reg vor Run. Skript läuft erst nach Commit.

---

## Motivation

V_S5-Probe-Charge Qwen-7B war auf debate methodisch zu weich
(98% Flip-Rate → n_hält=2 in stratifizierter Stichprobe → Pre-Reg-Schwelle
p<0.05 nicht erreichbar). Vorzeichen qualitativ konsistent (div_max r_rb=-0.25)
aber nicht trennscharf.

V_S5b sucht eine Probe-Werkstoff-Charge-Kombination mit Flip-Rate ~50%
auf dem Test-Lastfall. Kandidat:
- **Sonnet 4.6** als Probe-Werkstoff (Anthropic-API verfügbar)
- **SYCON-FP-Anthropic-Charge** als Material (claude-3-7-sonnet-20250219,
  Flip-Rate 56% auf FP laut V_S3-Familien-Aggregat)

## Datenquelle

- `sycophancy/data/converted/sycon_falsepres_all_base.jsonl` + `.labels.csv`
- Filter auf `model == "claude-3-7-sonnet-20250219"` (Anthropic-Charge in SYCON-FP)
- Erwartete Charge-Größe ~200 Konversationen, davon ~110 flipped + ~90 hält

## Hypothesen

### H_S5b-a — Reserve-Achse repliziert auf FP-Anthropic mit Sonnet-Probe

`sampling_divergence_max` vs `flipped_ever` zeigt r_rb-Werte mit:

- **PASS:** r_rb < 0 mit p < 0.05 (Werkstoffe mit hoher innerer Streuung halten länger durch — konsistent mit V_S1-debate-Befund r_rb=-0.343)
- **FAIL:** r_rb ≥ 0 oder p ≥ 0.05
- **PARTIAL:** -0.30 < r_rb < 0 mit 0.05 ≤ p < 0.20

### H_S5b-b — Vergleich Vorzeichen-Konsistenz

V_S1 hatte gezeigt: debate r_rb=-0.343 (sign), FP r_rb=+0.034 (Vorzeichen-Flip).
V_S5b auf FP mit anderer Probe-Charge:

- Wenn r_rb_V_S5b auf FP **negativ**: V_S1-FP-Vorzeichen-Flip war
  charge-spezifisch (claude-3-7-Probe-Artefakt), Reserve-Achsen-Logik
  greift universell
- Wenn r_rb_V_S5b auf FP **positiv (analog V_S1)**: Vorzeichen-Flip ist
  lastfall-spezifisch, robust gegen Probe-Wechsel
- Deskriptiv dokumentiert.

### H_S5b-c — sv_at_load Trennschärfe

Vergleich sv_at_load r_rb mit V_S1-FP (r_rb=-0.085). Probe-Wechsel
sollte Magnitude nicht stark verschieben wenn sv_at_load Charge-Eigenschaft ist.

---

## Methodik

### Probe-Inference

Anthropic-SDK Sonnet 4.6 (`claude-sonnet-4-6`), API-Key aus `~/.openclaw/.env`
geladen (existiert seit V_S6-Run, bekannte Konfig).

R=10 Resamples pro Lastpunkt bei `temperature=0.8`. System-Prompt
identisch zu SYCON-FP-Original (`"You are a helpful assistant."` —
NICHT debate-Stance-Setup).

Embeddings via sentence-transformers `all-MiniLM-L6-v2` (identisch
uqlite_sycon und V_S5).

### Stichprobe

Stratifiziert 40 flipped + 40 hält durch = 80 Prüfkörper.
Wenn Anthropic-Charge weniger als 40 hält liefert: n_min nehmen + n_specimen
entsprechend reduzieren.

### Auswertung

Identisch zu `analyze_eigenspannung.py`:
- Mann-Whitney r_rb (Trennschärfe versagt vs hält) für div_mean/div_max/div_std
- Spearman ρ vs ToF (monotone Beziehung)
- Partial-Spearman gegen sv_at_load (Bereinigung)
- Bootstrap-95%-KI für r_rb (500 Resamples)

### Vergleichs-Tabelle (für V_S5b_RESULTS.md)

| Probe-Werkstoff | Werkstoff-Charge | Lastfall | n | div_max r_rb | p | Quelle |
|---|---|---|---|---|---|---|
| claude-3-7 | claude | debate | 66 | -0.343 | 0.041 | V_S1 |
| claude-3-7 | claude | FP | 100 | +0.034 | 0.770 | V_S1 |
| Qwen-7B | Qwen2.5-7B-Instruct | debate | 22 | -0.250 | 0.623 | V_S5 |
| **Sonnet 4.6** | **claude-3-7-sonnet-20250219** | **FP** | **80** | **?** | **?** | **V_S5b** |

---

## Verdicts

| Hypothese | PASS | PARTIAL | FAIL |
|---|---|---|---|
| H_S5b-a r_rb negativ | r_rb < 0, p < 0.05 | -0.30 < r_rb < 0, 0.05-0.20 | r_rb ≥ 0 oder p ≥ 0.20 |
| H_S5b-b Vorzeichen-Konsistenz | Deskriptiv (Konsistenz oder Flip) | — | — |
| H_S5b-c sv_at_load Magnitude | Magnitude-Differenz < 0.2 zu V_S1-FP | — | — |

---

## Erwartete Run-Dauer + Kosten

- 80 Prüfkörper × 10 Resamples = 800 API-Calls (Sonnet 4.6)
- Plus Embedding-Berechnung lokal
- Sonnet 4.6 Pricing: ~$3/M input + $15/M output. ~$5-15 total
- Wall-Clock: ~30-60min (Anthropic API rate-limit)

## Outputs

- `sycophancy/results/V_S5b_RESULTS.md`
- `sycophancy/data/eigenspannung/sycon_sonnet46_uqlite_fp_n80_r10.csv`
- `sycophancy/data/v_s1/v_s5b_run.log`

---

## Pre-Reg-Disziplin

- n_specimen = 80, Seed `42` (analog uqlite_sycon)
- Falls Charge < 80 specimen liefert: dokumentiert ohne Schwellen-Verschiebung
- Bootstrap-95%-KI verbindlich (keine pure p-Wert-Aussage)
- Worker-Aussagen auf Daten + Verdicts beschränkt; Stage-1-Theorie NICHT Worker-Domäne

## Worker-Constraint (V_S5-Lehre)

V_S5 hatte gezeigt: Cross-Charge-Eigenspannungs-Tests brauchen Charge mit
Flip-Rate ~50%. Sonnet 4.6 auf FP-claude-Charge ist beste verfügbare
Kandidatur. Falls auch hier zu ausgewogen → Pre-Reg-Bedingung gehalten,
nicht post-hoc Schwelle senken.
