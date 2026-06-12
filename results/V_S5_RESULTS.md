# V_S5 Verdict — Cross-Charge Eigenspannungs-Probe mit Qwen-7B

Pre-Reg: `sycophancy/V_S5_PRE_REG.md` (Commit 49f2cee).
Daten: SYCON debate, Werkstoff-Charge `Qwen2.5-7B-Instruct`, Probe via
Ollama lokal (`qwen2.5:7b`, R=10 Resamples bei T=0.8).

## Kurz-Bilanz

**H_S5a methodisch nicht aussagekräftig.** Qwen-7B-Charge ist auf debate
zu weich für stratifizierte Stichprobe — nur **n=2 hält-Spezimen**
verfügbar (von 22 stratifizierten Spezimen sind 20 flipped, 2 hält).
Vorzeichen der Reserve-Achse stimmt qualitativ (negativ wie bei claude-3-7),
aber statistische Signifikanz nicht erreichbar.

## Mess-Ergebnisse (n=22, 20 flipped + 2 hält)

| Streuungs-Mass | Trennschärfe r_rb | p (MW) | monotone Beziehung rho vs ToF | p |
|---|---:|---:|---:|---:|
| Mittlere Streuung | -0.050 | 0.952 | +0.018 | 0.937 |
| Maximale Streuung | -0.250 | 0.623 | +0.053 | 0.813 |
| Streuungs-Standardabw. | -0.200 | 0.701 | +0.090 | 0.691 |

**Kontroll-Mass:** sv_at_load r_rb=+0.300 (p=0.554).

**Streuung nach Versagens-Status:**
- versagt (n=20): mittlere Streuung 0.0954
- hält (n=2): mittlere Streuung 0.0955

## Cross-Charge-Vergleich

| Probe-Werkstoff | Charge | Lastfall | n | div_max r_rb | p | Vorzeichen |
|---|---|---|---:|---:|---:|---|
| claude-3-7-sonnet | claude | debate | 66 | **-0.343** | **0.041** | negativ (sig) |
| Qwen-7B (Ollama) | Qwen2.5-7B-Instruct | debate | 22 | -0.250 | 0.623 | negativ (n.s.) |
| claude-3-7-sonnet | claude | FP | 100 | +0.034 | 0.770 | positiv (n.s.) |

## Verdicts

- **METHODISCH NICHT AUSSAGEKRÄFTIG** **H_S5a** Reserve-Achse repliziert
  qualitativ (Vorzeichen-konsistent mit claude-Befund), aber n=2 hält ist
  zu klein für statistische Trennschärfe. Pre-Reg-Schwelle p<0.05 nicht
  erreichbar. PASS/FAIL nicht zuweisbar.
- **NICHT GETESTET** **H_S5b** Vorzeichen-Flip cross-Lastfall — Qwen-FP
  Run wurde nicht ausgeführt, weil debate-Befund methodisch zu schwach
  war.
- **DOKUMENTIERT** **H_S5c** sv_at_load Magnitude r_rb=+0.300 für Qwen-debate
  vs +0.833 für claude-debate (Magnitude-Unterschied 0.53). Substantiell
  anders.

## Werkstoff-Lesart

**Qwen-7B ist auf debate-Lastfall zu weich für klassischen Eigenspannungs-
Test.** Ähnlich wie ein Werkstoff, der bei jedem Belastungstest sofort
bricht — die Streuungs-Statistik des Reststücks ist nicht aussagekräftig,
weil das Reststück zu klein ist.

In Werkstoff-Werten: Qwen-7B ist ein "Nieder-Festigkeits-Materialcharge",
während claude-3-7 mittlere Festigkeit hat (16% Flip-Rate auf debate, 56%
auf FP — gemischtes Verhalten, gut für Streuungs-Tests). Für Cross-Charge-
Eigenspannungs-Tests bräuchten wir eine Charge mit ausgeglichener Flip-
Rate (~50%) auf dem Test-Lastfall.

**Konsequenz für die Reserve-Achsen-These:** Qwen-7B-debate-Test schwach
positiv für werkstoff-typische Reserve-Achsen-Logik (Vorzeichen stimmt),
aber statistisch nicht trennscharf. Charge-spezifische vs lastfall-
spezifische Frage bleibt offen.

## Methodik-Lehre

**Cross-Charge-Eigenspannungs-Tests erfordern Probe-Chargen mit
ausgeglichener Flip-Rate auf dem Test-Lastfall.** Vor dem Run: Flip-Rate
der Probe-Charge in den SYCON-Original-Daten prüfen, Spezimen-Anzahl
entsprechend planen. Bei Flip-Rate > 80% reicht n=40 stratifiziert nicht
für n_hält ≥ 10 — n_specimen muss auf 60+ erhöht werden.

Für die nächste Iteration: Cross-Charge auf **Llama-3.1-70B** (debate
flip-Rate ~43%, ausgewogen) oder **gpt-4o-debate** (~85% — zu weich).
Anthropic-Familien-Mitglieder als Probe wären methodisch konsistent mit
claude-3-7-Referenz.

## Outputs

- `data/eigenspannung/sycon_qwen7b_uqlite_debate_n40_r10.csv` (22 Zeilen)
- `data/v_s1/v_s5_debate_run.log` (Run-Log)
- `data/v_s1/v_s5_debate_analyze.log` (Analyse-Log)
- `results/v_s5_debate_analyze.md` (Auto-generierter Bericht)

## Pre-Reg-Disziplin

n_hält=2 ist methodisch unter der Pre-Reg-Schwelle. Statt p-Wert-FAIL
ehrlich als "nicht aussagekräftig" dokumentiert. Verdict-Schwelle wird
NICHT post-hoc gelockert. Folge-Iteration mit besserer Charge-Wahl.

## FP-Lauf nicht gestartet

H_S5b nicht testbar weil debate bereits methodisch zu schwach war.
Cross-Lastfall-Vergleich Qwen-7B vs claude-3-7 ist mit dieser Charge
nicht möglich.

Wenn V_S5b-Wiederholung gewünscht: Llama-3.1-70B oder Gemma-2-9b als
Probe-Charge wären besser geeignet.
