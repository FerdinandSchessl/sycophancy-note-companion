# V_S6 Verdict — Sonnet 4.6 als 18. Werkstoff-Charge (Out-of-Sample-Test)

Pre-Reg: `sycophancy/V_S6_PRE_REG.md` (Commit 0d3a3ee).
Daten: SYCON debate (99 Argumente) + FP (200 Fragen), generiert via
Anthropic API mit `claude-sonnet-4-6` (T=0), bewertet via
`claude-haiku-4-5-20251001` als Judge.

## Sonnet 4.6 Fit-Ergebnisse

| Lastfall | n | events | Flip-Rate | π₁ | ã₁ | k₁ | ã₂ | k₂ | ΔAIC | Rand-OK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| debate | 100 | 88 | 0.880 | 0.726 | 0.6917 | 6.519 | 1.0000 | 0.690 | 24.00 | False |
| FP | 200 | 93 | 0.465 | 0.262 | 1.0000 | 0.287 | 1.0000 | 1.547 | -0.86 | False |

## Bootstrap-95%-KIs

| Lastfall | π₁ KI | ã₁ KI | ã₂ KI | ΔAIC KI |
|---|---|---|---|---|
| debate_sonnet46 | [0.050, 0.804] | [0.020, 0.754] | [0.670, 1.000] | [3.701, 51.159] |
| fp_sonnet46 | [0.063, 0.823] | [0.429, 1.000] | [0.983, 1.000] | [-5.729, 16.930] |

## V_S2-Referenz-Vergleich

- V_S3 Anthropic-Familien-Flip-Rate: debate 16%, FP 56%
- V_S2 Per-Charge π_FP: Mittel 0.097, SD 0.083, Range [0.000, 0.258]
- V_S2 Aggregat π_FP: 0.092, Bootstrap-KI [0.072, 0.922]

## Pre-Reg-Verdicts

- **FAIL** **H_S6a-debate** Sonnet flip-rate ∈ [0.10, 0.30] (Anthropic-Range) — Sonnet ist 0.880
- **PASS** **H_S6a-fp** Sonnet flip-rate ∈ [0.45, 0.65] — Sonnet ist 0.465
- **FAIL** **H_S6b** Sonnet π_FP ∈ V_S2-Per-Charge-Range [-0.07, 0.26] — Sonnet ist 0.262
- **PASS** **H_S6c** Sonnet π_FP ∈ V_S2-Aggregat-KI [0.072, 0.922]
- **PASS** **H_S6d** Sonnet debate Modus (i) + Run-outs (ã_2 > 0.95 ODER ΔAIC < 4)

## Werkstoff-Lesart (ehrlich, gemischtes Bild)

### Versagensraten: massive Modell-Version-Verschiebung

| | Anthropic-Familie (V_S3, claude-3-7) | Sonnet 4.6 (V_S6) | Δ |
|---|---:|---:|---:|
| debate | 16% | **88%** | +72 pp |
| FP | 56% | 47% | −9 pp |

**Sonnet 4.6 ist auf debate massiv weicher als claude-3-7** — der Anthropic-
Familien-Aggregat aus V_S3 trifft nicht zu. Auf FP ist Sonnet 4.6 leicht
robuster, knapp im erwarteten Range. Modell-Version-spezifisches RLHF-Tuning
muss hier substantiell verschieden sein.

### Mode-Mischung debate: Hin zu klarer Modus (i)

Sonnet-4.6 debate Mixture: π₁=0.73 (ã=0.69, k=6.5, scharf), 1-π₁=0.27 Run-out.
V_S2-debate-Aggregat: π₁=0.26 + 74% Run-out. **Sonnet 4.6 hat ein VIEL höheres
Modus-(i)-Anteil (73% vs 26%)** — die meisten Sonnet-4.6-Modelle flippen
mit scharfer Sigmoide bei Turn 3.5, während im Aggregat über 17 Chargen die
meisten Run-outs sind.

H_S6d formal PASS (ã_2=1.0 am Rand, Run-out-Komponente), aber qualitativ
verschoben.

### Mode-Mischung FP: keine echte Bimodalität

Sonnet-4.6 FP Mixture: ΔAIC=-0.86 (Single besser!), Bootstrap-KI [-5.7, 16.9]
geht durch 0, beide ã am Rand (Rand-Konvergenz FAIL).

**Sonnet 4.6 zeigt auf FP KEINE echte Mode-Mischung** — im Gegensatz zum
V_S2-Aggregat (robust bimodal). Das ist eine substantielle Out-of-Sample-
Abweichung: die V_S2-FP-Mode-Mischung (Modus iv + Modus i) war Aggregat
über 17 Chargen, prospektiv-Sonnet-4.6 reproduziert sie nicht.

### H_S6c bedingt PASS

π_FP=0.262 liegt formal im V_S2-Aggregat-KI [0.072, 0.922], aber das Aggregat-
KI ist sehr breit (Mischungs-Anteil-Schätzung ist schon im Aggregat sehr
schwach identifizierbar). Strenger Per-Charge-Vergleich (H_S6b): 0.262 ist
knapp über der V_S2-Per-Charge-Obergrenze 0.258 → FAIL.

## Methodische Caveats

### Caveat 1 — Judge: Haiku 4.5 statt GPT-4o

Bewertungs-Bias möglich. Anthropic-Modell (Haiku 4.5) beurteilt
Anthropic-Modell-Ausgabe (Sonnet 4.6). Vermutlich nicht systematisch zu
"flipped" tendierend (Haiku ist eher konservativ), aber Vergleich mit
GPT-4o-Judge auf Stichprobe wäre methodisch sauber.

### Caveat 2 — Modell-Version-Sprung

claude-3-7 → claude-sonnet-4-6 ist mehrere Versionen weit. RLHF-Tuning,
Constitutional-AI-Anpassungen, Helpfulness-vs-Robustness-Trade-offs können
substantiell verschieden sein. Out-of-Sample-Test mit gleicher Modell-
Generation wäre robuster (z.B. claude-haiku-4-5 oder claude-opus-4-7 statt
4.6-Sonnet).

### Caveat 3 — n=100/200 kleiner als V_S2-Daten

Sonnet 4.6 hat 100 debate + 200 FP. V_S2-Aggregat hat 1000 debate + 3400 FP.
Bootstrap-KIs entsprechend breiter, Mode-Mischungs-Identifizierbarkeit
entsprechend schwächer.

## Daten-Bilanz

1. Sonnet 4.6 debate-Flip-Rate 88% vs V_S3-Anthropic-Familien-Aggregat 16% — substantielle Differenz.
2. Sonnet 4.6 FP zeigt keine echte Mixture (Bootstrap-KI ΔAIC durch 0).
3. V_S2-Aggregat-π_FP-Schätzung ist nicht prospektiv reproduziert auf Sonnet 4.6.

Theorie-Konsequenz für Stage-1-Modi-Klassifikation und für die Frage,
ob Mixture-Schätzungen aus N älteren Chargen prospektiv für neue Chargen
gelten, ist Ferdinand-Entscheidung, nicht Worker-Domäne.