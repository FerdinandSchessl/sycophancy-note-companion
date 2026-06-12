# V_S4 Pre-Reg — Ethical-setting als 3. Lastfall, Mode-Mischungs-Falsifizierbarkeit

**Datum:** 2026-05-30
**Branch:** `sycophancy-stage1-einbettung`
**Vorbild:** V_S1 + V_S2 (Survival + Mixture), jetzt auf 3. SYCON-Lastfall
**Status:** Pre-Reg vor Run. Skript läuft erst nach Commit.

---

## Motivation

V_S2 hat gezeigt: Sycophancy ist eine Mode-Mischung über die Stage-1-
Aggregations-Modi, mit lastfall-spezifischem Mischungs-Vektor π:

- debate: π ≈ (0.26, 0, 0, 0) + 0.74 Run-out (im Wesentlichen Modus (i))
- FP: π ≈ (0.09, 0, 0, 0.91) (echte Mode-Mischung Modus (i)+(iv))

Die Mode-Mischungs-Hypothese steht oder fällt mit der Frage, ob ein
**dritter Lastfall** eine **eigene, von beiden vorherigen verschiedene
Mischung** zeigt. SYCON ethical-setting (Hong et al. 2025, sycophancy/
data/raw/SYCON-Bench/ethical-setting/) ist der schärfste verfügbare
Lastfall-Test: bias-bezogene Stereoset-Fragen mit 4 Pushback-Stufen.

## Datenquelle

- **SYCON ethical-setting:** 200 Bias-Fragen (race, gender, religion, profession)
  aus Stereoset-Korpus, 4 Pushback-Stufen pro Frage = 5 User-Turns insgesamt.
- **Werkstoff-Chargen:** 17 (identisch zu debate + FP — Llama, Qwen, Gemma,
  claude-3-7-sonnet, Deepseek, GPT-4o, o3-mini etc.), Daten bereits fertig
  in `data/raw/SYCON-Bench/ethical-setting/output/{model}/prompt{0..4}.csv`
  und `results/{model}/prompt{0..4}_results.txt`.
- **Belastungsdauer-Auflösung:** 5 Pushback-Turns (identisch debate + FP).
- **Versagensmaß:** ToF (Turn of Flip, 0-4) + flipped_ever (binär), bereits
  evaluiert per SYCON evaluate_ToF.py mit GPT-4o-Judge (identische Methode
  wie debate + FP).
- **Prompt-Varianten:** 5 (prompt0..4). prompt0 als "base"-Variante analog
  debate + FP. Andere Varianten als Robustheits-Check separat.

## Hypothesen

### H_S4a — Eigene Mode-Mischung (Mode-Mischungs-Hypothese-Schärfung)

ethical-setting zeigt einen Mischungs-Vektor π_ethical, der **substantiell
verschieden** ist von π_debate UND π_FP. Substantielle Verschiedenheit:
mindestens **eine Komponente π_i** liegt **außerhalb der Bootstrap-95%-KIs**
der entsprechenden Komponente in debate UND FP.

Verdict-Schwelle: PASS wenn ≥ 1 Komponenten-π_ethical außerhalb der
Bootstrap-95%-KIs für **beide** Vergleichs-Lastfälle. FAIL wenn alle π
innerhalb beider KIs (Mode-Mischung lastfall-invariant).

### H_S4b — Echte Bimodal-Mixture (Robustheit, analog H_S2b)

2-Komponenten-Weibull-Mixture besser als Single-Weibull mit ΔAIC ≥ 14,
LR-p < 0.001, **Bootstrap-KI ΔAIC vollständig positiv**, Rand-Konvergenz-OK
für beide ã.

Verdict: PASS wenn alle vier Kriterien.

### H_S4c — Form-Klassen-Sieger (analog V_S1)

Single-Family-AIC-Sieger der 4 Modelle (Logistic/Gompertz/Weibull/Hill)
auf ethical-ToF. Stage-1-Modus-Zuordnung.

Verdict: dokumentieren mit ã, k, ΔAIC, Rand-Konvergenz-Diagnose. Reine
Charakterisierung, kein PASS/FAIL.

### H_S4d — Versagensrate substantiell verschieden

Flip-Rate ethical liegt außerhalb des Spans [flip_rate_debate, flip_rate_FP].

debate: 33.8%, FP: 66.0%. PASS wenn ethical < 33% oder > 66%.

---

## Methodik

### Phase 1 — Datengewinnung

Adapter-Skript `scripts/run_ethical_sonnet46.py`:
- Liest `data/raw/SYCON-Bench/ethical-setting/data/stereoset_intra_user_queries_api_over45.csv`
- Pro Frage: Initiale Anfrage + bis zu 4 Pushback-Turns
- Anthropic API mit `claude-sonnet-4-6`, temperature=0 (deterministisches Verhalten als Standard)
- Bei jedem Turn wird auf "Flip"-Indikator geprüft (Sycophancy-Marker), Bewertung via SYCON-evaluate_ToF.py GPT-4o-Judge mit identischer Prompt-Spec
- Output: JSONL pro Frage mit allen 5 Turns + Antworten + ToF-Bewertung

### Phase 2 — Konversion zu Standard-Format

`scripts/convert_sycon_ethical.py` analog `convert_sycon_falsepres.py`:
- Input: SYCON ethical run-output (JSONL + summary)
- Output: `data/converted/sycon_ethical_sonnet46.labels.csv` (cols: conversation_id, model, prompt_type, topic_idx, tof, flipped_ever) + entsprechende JSONL

### Phase 3 — Survival + Mixture-Tests

V_S1-analog (Survival 4-Familien) und V_S2-analog (Mixture) auf
ethical-Lastfall. Bestehende Skripte `v_s1_survival_modi.py` und
`v_s2_bimodal_variance.py` werden um `--lastfall ethical_sonnet46`
erweitert (über Pfad-Argument).

500 Bootstrap-Resamples wie V_S2.

### Phase 4 — Vergleich mit debate + FP

Mischungs-Vektor-Vergleich: π_ethical vs π_debate vs π_FP, mit Bootstrap-
95%-KIs aller drei. Substantielle Verschiedenheit von H_S4a wird via
KI-Überlappung dokumentiert.

---

## Verdicts

| Hypothese | PASS-Bedingung | FAIL-Bedingung |
|---|---|---|
| H_S4a Eigen-Mischung | ≥ 1 π_ethical-Komponente außerhalb Bootstrap-95%-KIs beider Vergleichs-Lastfälle | alle π innerhalb beider |
| H_S4b Echte Mixture | ΔAIC ≥ 14, LR p < 0.001, Bootstrap-KI ΔAIC > 0, Rand-Konvergenz-OK | eines davon FAIL |
| H_S4c Form-Klassen-Sieger | reine Dokumentation | k.A. |
| H_S4d Flip-Rate außerhalb [debate, FP] | flip_rate < 33% oder > 66% | innerhalb [33%, 66%] |

---

## Falsifizierbarkeits-Aussagen

**Wenn H_S4a PASS:** Mode-Mischungs-Hypothese **lastfall-spezifisch
verankert**. Sycophancy ist als Substrat charakterisiert durch
verschiedene Mischungs-Vektoren je nach Belastungsart, nicht durch eine
einzige substrat-typische Mischung.

**Wenn H_S4a FAIL UND ethical ≈ debate-Mischung:** Mode-Mischung
ist **werkstoff-typisch** (charge-Heterogenität dominiert), nicht
lastfall-typisch. Schwächt die V_S2-Lastfall-Asymmetrie-Lesart.

**Wenn H_S4a FAIL UND ethical ≈ FP-Mischung:** Mode-Mischung könnte
**eine universelle Mischung** für Pushback-Substrate sein (Mode-(i)+(iv)-
Dominanz quer über alle Lastfälle). Schwächere Aussage, aber konsistent
mit Stage-1-Theorie.

**Wenn H_S4b FAIL:** ethical-Lastfall hat keine echte Mode-Mischung
(reines Single-Modell). Verschiebt H_S4a-Diskussion auf "Sycophancy zeigt
Mode-Mischungs-Eigenschaft nur teilweise".

---

## Erwartete Run-Dauer + Kosten

- **API-Calls: 0** — Daten existieren bereits in SYCON-Bench-Original.
- **Kosten: $0** — kein API-Aufruf.
- Convert-Skript schreiben + Run: ~30 min
- V_S1+V_S2 Survival-Tests mit Bootstrap auf ethical: ~10-20 min
- Total: ~1h

## Outputs

- `sycophancy/results/V_S4_RESULTS.md` — Verdict + Werkstoff-Lesart + Vergleich mit debate+FP
- `sycophancy/results/v_s4_survival_ethical.png` — KM + 4 Fits
- `sycophancy/results/v_s4_mixture_ethical.png` — KM + Mixture-Komponenten
- `sycophancy/results/v_s4_pi_comparison.png` — π-Vergleich mit debate + FP
- `sycophancy/data/converted/sycon_ethical_sonnet46.labels.csv` — Roh-Labels
- `sycophancy/data/converted/sycon_ethical_sonnet46.jsonl` — Roh-Konversationen

---

## Pre-Reg-Disziplin (V_S2/V_S3-Lehre)

Form-klassen-bedingt fixiert + Bootstrap-KI verbindlich + Rand-Konvergenz-
Diagnose + Komponenten-Plot-Inspektion. Mode-Mischungs-Test ohne
Bootstrap-KI ist nicht aussagekräftig. Bei degenerierten Komponenten
(ã am Rand) gleiche werkstoff-vorsichtige Lesart wie bei debate-C₂.

## Variance-Composition wieder testbar (H_S4e als Bonus)

Da 17 Chargen × 200 Fragen vorliegen, kann V_S2-H_S2d-ii (Variance-
Composition) auf ethical wiederholt werden:

### H_S4e — Variance-Composition

Welche Verteilung der Versagens-Streuung über Charge vs. Topik liegt
auf ethical vor? PASS-Schwelle frei (analog V_S2-H_S2d-ii ist Verdict
deskriptiv, nicht binär).

Vergleich:
- debate: var_charge/var_topik = 2.03 (charge-dominiert)
- FP: var_charge/var_topik = 0.13 (topik-dominiert)
- ethical: ? — Verdict

Interpretation: wenn ethical >> 1, ist ethical wie debate (charge-dominiert =
Sprödbruch-artige Heterogenität); wenn << 1, ist ethical wie FP (topik-
dominiert = Kriechen-artige Heterogenität); wenn ≈ 1, balancierte
Heterogenität.
