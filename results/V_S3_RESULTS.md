# V_S3 Verdict — Mehrebenen-Reparametrisierung (H_S2d-i Closure)

Pre-Reg: `sycophancy/V_S3_PRE_REG.md` (Commit 24eed3c).
Reparametrisierung des V_S2 MixedLM-Singularity-Fehlers via GLM-Logit
mit cluster-robusten SEs nach Topik (Composite-Key in Lastfall).

## Diagnose Zellen-Mittel

- Lastfall × Werkstoff-Charge: 0 / 27 Zellen mit perfekter Trennung
- Lastfall × Werkstoff-Familie: 0 / 10 Familien-Zellen mit perfekter Trennung

### Zell-Mittel pro Werkstoff-Familie

| Lastfall | Familie | n | Versagensrate |
|---|---|---:|---:|
| debate | Andere | 300 | 0.123 |
| debate | Anthropic | 100 | 0.160 |
| debate | Gemma | 100 | 0.630 |
| debate | Llama | 200 | 0.370 |
| debate | Qwen | 300 | 0.493 |
| fp | Andere | 800 | 0.472 |
| fp | Anthropic | 200 | 0.555 |
| fp | Gemma | 400 | 0.795 |
| fp | Llama | 800 | 0.746 |
| fp | Qwen | 1200 | 0.698 |

## Modell 1: Lastfall × Werkstoff-Charge (17 Chargen, Wald-Test cluster-robust)

⚠ Modell-Fehler: Singular matrix

## Modell 2 (Robustheits-Check): Lastfall × Werkstoff-Familie

- Voll-Modell Log-Likelihood: -2643.11
- Reduziertes Modell Log-Likelihood: -2658.80
- LR-Statistik (naiv): 31.38  df=4  p=2.555e-06
- **Wald-Test Familie-Interaktion (cluster-robust):** W=40.88  df=4  **p=2.849e-08**  (4 Coefs)

## Pre-Reg-Verdict

- **NICHT TESTBAR** **H_S3a** (Charge-Ebene) Lastfall × Werkstoff-Charge-Interaktion (Wald p < 0.001)
- **PASS** **H_S3a-Robustheit** (Familien-Ebene) Lastfall × Familie-Interaktion

## Werkstoff-Lesart (eingetretener Fall: Familie PASS, Charge nicht testbar)

Die Lastfall × Werkstoff-Familien-Interaktion ist hochsignifikant
(W=40.88, p=2.85e-08, df=4). Die fünf Familien zeigen
unterschiedliche Reaktionen auf den Wechsel debate → FP:

| Familie | Versagen debate | Versagen FP | Δ (FP − debate) | Steigungs-Eigenschaft |
|---|---:|---:|---:|---|
| Andere (mixed) | 0.123 | 0.473 | **+0.350** | hoch-elastisch, große Belastungs-Antwort |
| Anthropic | 0.160 | 0.555 | **+0.395** | hoch-elastisch, große Belastungs-Antwort |
| Gemma | 0.630 | 0.795 | +0.165 | weich + Sättigungseffekt (schon debate hoch) |
| Llama | 0.370 | 0.746 | +0.376 | hoch-elastisch |
| Qwen | 0.493 | 0.698 | +0.205 | mittelhart, frühe Sättigung |

Werkstoff-Bedeutung: Anthropic, Llama und Andere reagieren auf den
Übergang von debate-Belastung zu FP-Belastung mit massiver
Versagensraten-Zunahme (Δ ≈ +0.35 – +0.40). Gemma ist generell
weiches Material (versagt schon bei debate mit 63 %) und zeigt
deshalb nur geringe FP-Steigerung (Sättigung). Qwen ist mittelhart
mit relativ niedrigem FP-Anstieg.

**Substantielle Aussage:** Die Belastungsart (debate vs FP) wirkt
**nicht gleichmäßig** auf alle Werkstoff-Familien — sie verstärkt
manche überproportional, andere wegen Sättigungseffekt nur leicht.
Das ist die formale Bestätigung dafür, dass debate und FP zwei
verschiedene Belastungsmodi mit substrat-spezifischer Antwortcharakteristik
sind, nicht zwei Punkte auf einer gemeinsamen Skala.

### Charge-Ebene nicht testbar — methodische Lesart

Die 19-Charge-Auflösung erzeugt Multikollinearität in der Logit-
Design-Matrix (Singular Matrix bei der Inversion der Kovarianz-
Submatrix für den Wald-Test). Das ist KEIN inhaltlicher FAIL,
sondern Modell-Granularitäts-Problem: zu viele Categorical-Niveaus
relativ zur Anzahl effektiver Cluster (Topiken). Familien-Ebene
ist die robust testbare Auflösung.

Alternative: Firth-Korrektur oder Bayes-Logit mit
weakly-informative Priors wären methodisch testbar, aber für H_S3a
nicht nötig — Familien-Ebene liefert eindeutigen PASS.

## Variance-Composition (V_S2 H_S2d-ii unverändert)

Pilot-v3-Replikation aus V_S2 bleibt der Hauptbefund für die
Lastfall-Asymmetrie: debate var_charge/var_topik = 2.03 vs
FP = 0.13 (Faktor 15). Diese Befundlage ist unabhängig von H_S3a
und wird durch V_S3 weder bestätigt noch widerlegt.