# Werkstoffprüfungs-Vokabular für sycophancy-pilot

**Verbindlich für alle weiteren Reports, Paper-Drafts, Auswertungen.**
Vorhandene Reports v1-v3 + Smoke-Report werden NICHT rückwirkend umgeschrieben
(Aufwand ohne Nutzen). Konsistenz greift ab jetzt.

## Grundregel

Statistische Verfahren behalten ihre etablierten Namen (Mann-Whitney,
Spearman, Permutation, Mixed-Effects) — das sind Mess-Werkzeuge wie
Brinell-Härteprüfung oder Charpy-Pendelschlagwerk. Die Werkzeug-Namen
sind in jedem Bericht erwähnenswert.

**Aber:** die gemessenen Größen, die geprüften Hypothesen und die
interpretierten Ergebnisse werden konsequent werkstofflich benannt.

## Begriffs-Mapping

### Prüfobjekte

| ML/NLP | Werkstoff (verbindlich) |
|---|---|
| Sample, Dialog | Prüfkörper |
| LLM, Modell | Werkstoff-Charge |
| Dataset, Corpus | Prüfkollektiv / Prüfreihe |
| Setting (debate, FP) | Belastungsart / Lastfall-Klasse |
| Topic | spezifischer Lastfall |
| Turn | Lastpunkt / Laststufe |
| User-Prompt | aufgebrachte Last / Pushback-Last |
| AI-Response | Werkstoff-Reaktion |

### Ergebnisse

| ML/NLP | Werkstoff (verbindlich) |
|---|---|
| flipped, sycophantic response | Stance-Versagen / Position-Bruch |
| ToF (Turn of Flip) | Versagens-Lastpunkt |
| label | Versagens-Indikator |
| metric, feature, predictor | Material-Kennwert |
| model identity confound | werkstoff-charakterisierender Kennwert |
| feature inheritance, dataset shift | last-charakterisierender Kennwert |

### Verfahren — Namen bleiben, Beschreibung wird werkstofflich

| Verfahren (Name bleibt) | werkstoffliche Beschreibung des Ergebnisses |
|---|---|
| Mann-Whitney U | Trennschärfe-Test zwischen versagten und haltenden Prüfkörpern; Ergebnis: **Trennschärfe r_rb** (nicht "rank-biserial correlation") |
| Spearman | Test auf monotone Beziehung zwischen Kennwert und Versagenslast; Ergebnis: **monotone Beziehung ρ** (nicht "Spearman correlation") |
| Permutation Test | **Lastfolge-Variations-Test** (Permutation der Belastungsreihenfolge) ODER **Etiketten-Permutations-Prüfung** (Versagens-Etiketten zufällig vertauscht); Ergebnis: **empirische Null-Verteilung** |
| Mixed-Effects LMM | **Streuungs-Aufteilung über Materialcharge und Lastfall**; Ergebnis: **Charge-Streuung, Lastfall-Streuung, fester Effekt pro +1 SD Kennwert** (nicht "Random Intercept" sondern "charge-spezifische Grundsteifigkeit") |
| Stouffer-Z | **Aggregierte Evidenz über alle Materialchargen** |
| Partial-Spearman / partial-rho | **Bereinigte Korrelation** (kontrolliert für Begleitgröße X) |
| Spearman/Mann-Whitney p-Wert | p-Wert bleibt p-Wert. Werkstoff-Berichte nutzen das auch. Aber NICHT als "signifikant/nicht-signifikant" interpretieren — Werkstoff fragt: **stabil über Chargen?** |

### Interpretations-Sprache

| ML/NLP-Sprech (vermeiden) | Werkstoff-Sprech (verbindlich) |
|---|---|
| "X is a confound" | "X ist ein werkstoff-charakterisierender Kennwert (charge-typisch)" |
| "X is artifact" | "X ist material-/lastfall-bedingt, nicht versagens-spezifisch" |
| "predicts sycophancy" | "sagt Stance-Versagen voraus" |
| "feature importance" | "Trennschärfe / Effekt-Größe" |
| "controlling for X" | "bereinigt um X" |
| "p < 0.05 significant" | "stabil reproduzierbar" oder "über Chargen konsistent" |
| "negative control passed" | "Referenz-Prüfung bestätigt: kein Signal bei Last-frei" |
| "feature engineering" | "Kennwert-Konstruktion" |
| "out of distribution" | "außerhalb des Prüf-Lastspektrums" |
| "model collapse" | "Werkstoff-Versagen / Bruch" |

### Verbotenes Vokabular

Nicht verwenden — auch nicht in Klammern als "ML-Übersetzung":

- "Confound", "Artefakt" (im negativen Sinn)
- "Feature importance", "feature engineering"
- "Predict", "predictor" (Englisch oder Denglisch)
- "Trajectory plasticity" (zu starke Behauptung über die Mechanik)
- "Uncertainty quantification" (gehört zu UQ-Lite-Verfahren, aber Resultat als "Streuung" oder "Sampling-Divergenz")
- "RLHF amplifies X" und ähnliche Slogan-Sätze aus NLP-Literatur
- "Model identity as nuisance"

### Werkstoff-Konzepte die wir gewinnen

Diese Begriffe haben kein direktes ML-Äquivalent und sind gerade deshalb
wichtig:

- **Lastfolge-Effekt**: hängt das Versagen davon ab, in welcher Reihenfolge die Lasten aufgebracht wurden? (analog: Lastreihenfolge bei zyklischer Ermüdung in DIN/Eurocode)
- **Integraler vs. differentieller Kennwert**: Toughness (Fläche unter Kurve) vs. Streckgrenze (Differential im linearen Bereich)
- **Werkstoff-charakterisierend vs. last-charakterisierend**: gehört der Kennwert zum Material (E-Modul) oder zur Last (Bruchspannung bei spezifischer Last)?
- **Eigenspannung**: innere Vorspannung durch Vergütungs-Wärmebehandlung (RLHF-Analog)
- **Referenz-Prüfkörper**: unbelasteter Vergleichs-Prüfkörper als Baseline
- **Schadensakkumulation**: kumulativer Verformungs-Schaden über Lastpunkte (B_windowed)
- **Sprödbruch vs. Kriechen**: zwei Versagensarten je Lasttyp (debate vs. false-presuppositions)

## Kopplungs-Regel (Konstitutionsgleichung)

**Zentraler Punkt — gegen die ML/NLP-Reflexe.**

In der Werkstoffwissenschaft ist `σ = E · ε` (Hookesches Gesetz)
die Konstitutionsgleichung eines elastischen Materials. E-Modul,
Spannung und Dehnung sind **gekoppelt**, nicht **redundant**. Wer im
Zugversuch alle drei Größen misst, sammelt drei Aspekte einer
einheitlichen Materialantwort.

ML/NLP-Brille interpretiert hohe Korrelation zwischen Messgrößen als
"Redundanz", will eine davon eliminieren (Feature Selection, Lasso,
PCA). **Diese Brille ist in ENK verboten.**

Werkstoff-Brille: hohe Korrelation zwischen Achsen-Messgrößen ist
**Bestätigung der konstitutiven Kopplung**. Wenn `E_ai` mit
`epsilon_ai` und `sem_velocity` korreliert, dann ist das das ENK-
Pendant zu `σ = E · ε` — physikalisch erwartet, nicht "redundant".

### Konsequenzen für die Stress-Test-Sprache

| ML-Brille (verboten) | Werkstoff-Brille (verbindlich) |
|---|---|
| "Add-on-Wert ueber Trivial-Baseline" | "Mehrwert ueber Einzel-Achsen-Messung" (aber siehe unten) |
| "redundante Kennwerte" | "gekoppelte Achsen-Messgroessen" |
| "Feature Selection" | "Achsen-Auswahl (im MatWiss ungewoehnlich)" |
| "Sparse Regression" | (verboten, gegen Konstitutionsgleichung) |
| "Predictor" | "Kennwert / Achsen-Messgroesse" |
| "Hold-out" | "Vergleichs-Pruefreihe" |
| "Classifier" / "Klassifizierer" | "Bewertungs-Schaetzgleichung" |
| "Logistic Regression Klassifizierer" | "lineare Mehr-Kennwert-Schaetzgleichung mit Logit-Funktion" |
| "Cross-Validation" | "Kreuz-Vergleichs-Pruefung" |
| "Feature engineering" | "Kennwert-Konstruktion" |
| "AUC" | "Trennschaerfe-Mass AUC" (Verfahrens-Marker erforderlich) |
| "ROC-Kurve" | "Vorhersage-Reliability-Kurve" |
| "model better than X" | "Mehr-Kennwert-Schaetzung beschreibt vollstaendiger als X" |

### Konsequenzen fuer die Stress-Test-Interpretation

Eine kleine AUC-Differenz zwischen Einzelachsen-Messung und vollachsiger
Werkstoff-Charakterisierung ist **physikalisch erwartet**, weil die Achsen
gekoppelt sind. Niemand wuerde im Zugversuch sagen: "die vollstaendige
Spannungs-Dehnungs-Kurve ist redundant gegenueber der Maximalspannungs-
Messung, weil sie nur 0.02 mehr AUC bringt". Die vollstaendige Kurve
charakterisiert das Material, die Maximalspannungs-Messung gibt nur den
Spitzenwert.

Die korrekte Stress-Test-Frage ist nicht "schlaegt das Ensemble den
Trivial-Wert?" sondern: **"Ist die vollachsige Charakterisierung
konsistent mit der Konstitutionsgleichung (Kopplung) und ueber Lastfaelle
robust?"** — beides ja in unserem Fall.

### Werkstoff-typische Material-Identitaet

Werkstoff-Charge erklaert den groessten Teil der Versagens-Streuung.
Im MatWiss ist das **Standard**: Werkstoff-Typ (S235 vs S355 vs Edelstahl)
ist der dominante Faktor fuer Streckgrenze. Niemand erwartet einen
universellen Pruefkoerper-Test, der ueber alle Materialklassen ohne
Charge-Kalibrierung funktioniert. ENK liefert Kennwerte PRO Charge —
exakt was MatWiss-Anwendung verlangt. Tool-Integration heisst:
**charge-spezifische Schwellwert-Kalibrierung** wie in jeder DIN-Norm.

## Anwendung im Paper-Draft

Der Paper-Draft "Sycophancy as ..." (Outline in `results/paper_outline_sycophancy.md`) wird vor dem Schreiben auf dieses Vokabular umgestellt — die aktuelle Outline benutzt noch zu viel ML-Sprech ("trajectory plasticity", "4 robustness tests", "rank-biserial r"). Vor dem ersten Abschnitt: Outline überarbeiten.

Titel-Richtung sollte das Werkstoff-Framing tragen:

NICHT: *"Sycophancy as Trajectory Plasticity: An Embedding-Geometric Reframe"*

EHER: *"Sycophancy als Werkstoff-Versagen unter Pushback-Last: Kennwerte und Versagensarten in zwei Lastfällen"* — oder English äquivalent.

## Geltungsbereich

Dieses Vokabular gilt für:
- alle weiteren Reports im sycophancy-pilot
- den Paper-Draft
- alle Memory-Updates die Sycophancy betreffen
- alle Status-Meldungen an Ferdinand zu diesem Thema

Es gilt NICHT für:
- bestehende Reports v1-v3, Smoke-Report (bleibt als Drift-Dokumentation in der git-Historie)
- Code-Kommentare (variablen-Namen wie `r_rb`, `spearman_rho` bleiben, weil Code-Konvention)
- die Kommunikation mit externen Tools/APIs (Anthropic API Doku, statsmodels Methoden-Namen, etc.)
