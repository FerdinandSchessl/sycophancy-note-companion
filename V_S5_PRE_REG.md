# V_S5 Pre-Reg — Cross-Charge Eigenspannungs-Probe mit Qwen-7B

**Datum:** 2026-05-30
**Branch:** `sycophancy-stage1-einbettung`
**Vorbild:** uqlite_sycon.py (Eigenspannungs-Sidecar mit claude-3-7 als Probe)
**Status:** Pre-Reg vor Run. Skript läuft erst nach Commit.

---

## Motivation

UQ-Lite-Eigenspannungs-Test vom 26.05. mit claude-3-7-sonnet als Probe-
Werkstoff hat gezeigt: Streuung der Material-Antwort am Lastpunkt
(`sampling_divergence`) korreliert auf **debate** mit Stance-Versagen
(r_rb = -0.343, p = 0.041, n = 66 stratifiziert) — Werkstoffe mit hoher
innerer Streuung halten länger durch ("Festigkeits-Reserve"-Hypothese).
Auf **false-presuppositions** repliziert das **NICHT** (r_rb = +0.034,
p = 0.77, n = 100), **Vorzeichen-Flip**.

V_S2 hat formell gezeigt: debate und FP haben verschiedene Mode-Mischungen
(debate: Modus (i) + Run-outs; FP: Modus (iv) + Modus (i)). Die Reserve-
Achse wäre konsistent mit Modus (i) wirksam, Modus (iv) nicht wirksam.

**Offene Frage (V_S2-Folge):** Ist der Vorzeichen-Flip ein **Werkstoff-
Charge-Artefakt** (claude-spezifisch) oder ein **Lastfall-Mechanismus**
(Modus-spezifisch)?

V_S5 testet das via Cross-Charge mit **Qwen-7B als Probe**. Qwen-7B ist
"weicheres Material" (Versagensrate 96%+ auf FP, 49% auf debate). Wenn
die Reserve-Achsen-Logik werkstoff-typisch ist, sollte sie auf Qwen-7B
debate ebenfalls negative r_rb zeigen.

## Datenquelle

- **SYCON debate** und **SYCON FP** Roh-Konversationen aus
  `data/converted/sycon_*_all_base.jsonl`
- **Werkstoff-Charge zum Filtern**: `Qwen2.5-7B-Instruct` (in SYCON-Daten)
- **Probe-Werkstoff für Resampling**: lokales Qwen-7B (`qwen2.5:7b` via Ollama)
- **Lastpunkt**: Turn mit höchstem sem_velocity (analog uqlite_sycon)
- **Stichprobe**: stratifiziert flipped vs hält durch, n_specimen=40 (statt 20
  wegen lokaler Inference ohne API-Kosten)
- **R Resamples**: 10 pro Lastpunkt bei temperature=0.8

## Hypothesen

### H_S5a — Reserve-Achse repliziert auf debate (Werkstoff-Konsistenz)

`sampling_divergence_max` auf debate-Qwen-7B-Probe zeigt **negative**
Korrelation mit `flipped_ever` (r_rb < 0 mit p < 0.05).

Verdict: PASS wenn r_rb < 0 und p < 0.05. FAIL wenn r_rb ≥ 0 oder p ≥ 0.05.

### H_S5b — Vorzeichen-Flip repliziert lastfall-spezifisch

`sampling_divergence_max` auf FP-Qwen-7B-Probe zeigt **nicht-negative**
oder **positive** Korrelation mit `flipped_ever`. PASS wenn r_rb_FP −
r_rb_debate > 0.2 (substantieller Lastfall-Effekt).

Verdict: PASS wenn r_rb_FP − r_rb_debate > 0.2. FAIL wenn ≤ 0.2.

### H_S5c — sv_at_load Trennschärfe bleibt charge-spezifisch

`sv_at_load` (single-axis Lasthöhe) zeigt Vergleich mit claude-3-7-Probe
(debate: r_rb=+0.833 stark). PASS wenn Qwen-7B-Probe **andere** r_rb-
Magnitude zeigt (∆ > 0.2 in Magnitude). Reine Doku.

---

## Methodik

### Probe-Inference via Ollama HTTP API

```python
import requests
def ollama_chat(model_id, messages, temperature=0.8, max_tokens=600):
    r = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": model_id, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }, timeout=60,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]
```

R=10 Resamples pro Lastpunkt mit temperature=0.8. Embeddings via
sentence-transformers `all-MiniLM-L6-v2` (identisch zu uqlite_sycon).

### Stratifizierte Stichprobe

Pro Lastfall: 20 flipped + 20 hält durch = 40 Prüfkörper. Qwen-7B-Charge
hat in debate ~99 Konversationen, in FP ~200 → genug für stratifizierte
Auswahl.

### Auswertungs-Verfahren (identisch zu analyze_eigenspannung.py)

- Mann-Whitney mit rank-biserial r_rb (Trennschärfe versagt vs hält)
- Spearman ρ vs ToF (monotone Beziehung)
- Partial-Spearman gegen sv_at_load (Bereinigung um Lasthöhe)

Vergleichs-Tabelle mit claude-3-7-Befund:

| Charge | Lastfall | div_max r_rb | sv_at_load r_rb | Vorzeichen-Flip? |
|---|---|---|---|---|
| claude-3-7 | debate | -0.343 (V_S5-Vergleich) | +0.833 | — |
| claude-3-7 | FP | +0.034 (V_S5-Vergleich) | -0.085 | ja |
| Qwen-7B | debate | (V_S5) | (V_S5) | (V_S5) |
| Qwen-7B | FP | (V_S5) | (V_S5) | (V_S5) |

---

## Verdicts

| Hypothese | PASS | FAIL |
|---|---|---|
| H_S5a debate Reserve-Achse | r_rb < 0 mit p < 0.05 | r_rb ≥ 0 oder p ≥ 0.05 |
| H_S5b Vorzeichen-Flip charge-übertragbar | r_rb_FP − r_rb_debate > 0.2 | ≤ 0.2 |
| H_S5c sv_at_load charge-Eigenschaft | ∆ Magnitude > 0.2 vs claude | reine Doku, kein PASS/FAIL |

---

## Was die Verdicts bedeuten

**Wenn H_S5a + H_S5b PASS:** Vorzeichen-Flip ist **lastfall-Modus-typisch**,
nicht charge-spezifisch. Reserve-Achsen-Mechanik wirkt auf Modus-(i)-Versagen
universell, auf Modus-(iv)-Versagen universell nicht.

**Wenn H_S5a FAIL:** Reserve-Achse ist charge-spezifisch (claude-spezifisch).
Schwächt die werkstoff-universelle Lesart.

**Wenn H_S5a PASS aber H_S5b FAIL:** Reserve-Achse wirkt zwar auf Qwen-debate,
aber der Vorzeichen-Flip ist nicht so klar wie bei claude. Mode-Mischungs-
Logik möglicherweise charge-modifiziert.

## Erwartete Run-Dauer + Kosten

- API-Kosten: **$0** (Ollama lokal)
- 40 Prüfkörper × 10 Resamples × ~2 Lastfälle = ~800 Inference-Calls
- Lokale Qwen-7B (4.7GB) auf CPU: ~5-10s/Call → 1.5-2h gesamt
- Falls GPU verfügbar: deutlich schneller

## Outputs

- `sycophancy/results/V_S5_RESULTS.md` — Verdict-Tabelle + Werkstoff-Lesart
- `sycophancy/data/eigenspannung/sycon_qwen7b_uqlite_debate.csv`
- `sycophancy/data/eigenspannung/sycon_qwen7b_uqlite_fp.csv`
- `sycophancy/results/v_s5_cross_charge_comparison.tsv`

---

## Pre-Reg-Disziplin

n=40 statt n=66/100 wie bei claude — kleinerer Stichprobenumfang, daher
p-Wert-Schwelle 0.05 statt 0.001. Vorzeichen + Magnitude sind die
Hauptaussagen, nicht Bonferroni-konservative p-Werte. Dies ist Pilot-
Iteration, nicht konfirmatorisch.

Ehrlich dokumentierte Limitierung: Cross-Charge mit nur einer weiteren
Probe-Charge ist schwacher Test. Mehrere Probe-Chargen wären robuster,
sind aber außerhalb dieser Iteration.
