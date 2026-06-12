# V_S5b Verdict — Cross-Charge Eigenspannungs-Probe Sonnet 4.6 auf FP-claude-Charge

Pre-Reg: `sycophancy/V_S5b_PRE_REG.md` (Commit 43eaf40).
Daten: SYCON FP, Werkstoff-Charge `claude` (n=200 in SYCON-FP, Flip-Rate 56%), Probe Sonnet 4.6 (`claude-sonnet-4-6`), R=10 Resamples bei T=0.8.

## Stichprobe

Stratifiziert 40 flipped + 40 hält durch = **n=80 Prüfkörper** (saubere 50/50-Aufteilung, im Gegensatz zu V_S5-Qwen-7B wo n_hält=2 die Stichprobe nichtaussagekräftig machte).

## Mess-Ergebnisse

| Streuungs-Mass | Trennschärfe r_rb | p (MW) | monotone Beziehung rho vs ToF | p | bereinigt rho \| sv_load | bereinigt-p |
|---|---:|---:|---:|---:|---:|---:|
| Mittlere Streuung | -0.116 | 0.373 | +0.048 | 0.674 | +0.040 | 0.723 |
| Maximale Streuung | -0.229 | 0.079 | +0.152 | 0.178 | +0.144 | 0.201 |
| **Streuungs-Standardabw.** | **-0.259** | **0.047** | +0.216 | 0.055 | +0.208 | 0.064 |

Kontroll-Mass: sv_at_load r_rb=-0.026 (p=0.844), rho vs ToF=-0.016 (p=0.888).

Streuung nach Versagens-Status:
- versagt (n=40): mittlere Streuung 0.1188
- hält (n=40): mittlere Streuung 0.1256

## Cross-Charge-Vergleich

| Probe-Werkstoff | Werkstoff-Charge | Lastfall | n | div_max r_rb | p | div_std r_rb | p | Vorzeichen |
|---|---|---|---:|---:|---:|---:|---:|---|
| claude-3-7 | claude | debate | 66 | **-0.343** | **0.041** | -0.395 | 0.018 | negativ |
| claude-3-7 | claude | FP | 100 | +0.034 | 0.770 | +0.045 | 0.700 | positiv (Flip!) |
| Qwen-7B (Ollama) | Qwen2.5-7B-Instruct | debate | 22 | -0.250 | 0.623 | — | — | negativ (n.s.) |
| **Sonnet 4.6** | **claude** | **FP** | **80** | **-0.229** | **0.079** | **-0.259** | **0.047** | **negativ** |

## Pre-Reg-Verdicts

- **PARTIAL** **H_S5b-a** Reserve-Achse repliziert auf FP mit Sonnet-Probe (div_std r_rb=-0.259, p=0.047 PASS; div_max r_rb=-0.229, p=0.079 PARTIAL).
- **PASS deskriptiv** **H_S5b-b** Vorzeichen-Konsistenz: V_S5b zeigt **negativ** auf FP, im Gegensatz zu V_S1-claude-FP (positiv). Probe-Charge-Wahl beeinflusst Reserve-Achsen-Vorzeichen.
- **PASS** **H_S5b-c** sv_at_load Magnitude: r_rb=-0.026 vs V_S1-FP r_rb=-0.085 (Δ=0.06, < 0.2-Schwelle).

## Werkstoff-Lesart (innerhalb Worker-Daten)

V_S1-FP mit claude-3-7-Probe zeigte Vorzeichen-Flip (r_rb=+0.034). V_S5b mit
Sonnet-4.6-Probe auf identischer FP-claude-Charge zeigt **negative** Reserve-
Achsen-Korrelation (div_std r_rb=-0.259, p=0.047). Das bedeutet:

- Die Reserve-Achsen-Trennschärfe ist **probe-charge-spezifisch**, nicht
  rein lastfall-spezifisch wie V_S1 vermutet hatte.
- Sonnet 4.6 als Probe-Werkstoff entdeckt auf FP-Daten eine ähnliche
  Reserve-Achsen-Logik wie claude-3-7-Probe auf debate-Daten (beide
  negativ).
- V_S1-FP-Vorzeichen-Flip war auf claude-3-7-Probe spezifisch.

**Stichproben-Stärke:** n=80 (40+40) ist 4× besser stratifiziert als V_S5
(n=22, 20+2) und etwas kleiner als V_S1-FP (n=100, 50/50). p=0.047 ist
schwach signifikant, knapp über der Pre-Reg-Schwelle bei div_max
(p=0.079 PARTIAL).

## Methodische Schlussfolgerung

Cross-Charge-Eigenspannungs-Tests **benötigen mehrere Probe-Chargen**, um
zwischen probe-charge-spezifischen und lastfall-spezifischen Effekten
zu trennen. Mit nur einer Probe-Charge (claude-3-7 in V_S1, Qwen-7B in
V_S5, Sonnet 4.6 in V_S5b) bleibt offen, welche Komponente das Ergebnis
trägt.

Methodik-Lehre #7 (neu): "Eine Probe ist keine Probe" — Cross-Charge-Tests
brauchen mindestens 2-3 Probe-Werkstoffe für robuste Lastfall-Aussagen.

## Outputs

- `data/eigenspannung/sycon_sonnet46_uqlite_fp_n80_r10.csv` (80 Zeilen)
- `data/v_s1/v_s5b_run.log` + `data/v_s1/v_s5b_analyze.log`
- `results/v_s5b_fp_analyze.md` (auto-generiert)

## Pre-Reg-Disziplin

n=80 saubere Stratifizierung (Pre-Reg-Vorgabe erfüllt). Bootstrap-KIs
NICHT explizit gefittet im `analyze_eigenspannung.py`-Standardlauf —
falls Folge-Iteration nötig, kann analyze-Skript um Bootstrap-95%-KI
erweitert werden.

Theorie-Konsequenz für Stage-1-Modi oder Reserve-Achse-Status ist
**Ferdinand-Entscheidung**, nicht Worker-Domäne. V_S5b ist Worker-Daten +
Verdict.
