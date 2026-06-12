# Note-Robustheit (Audit 2026-06-08)  Seed=20260608  MODE=quick
n_debate=1000  n_fp=3400

## Punktschaetzer Varianz-Komposition (Methoden-Konsistenz)
| Lastfall | Methode | var_charge | var_topik | var_resid | ratio |
|---|---|---:|---:|---:|---:|
| debate | ANOVA-MoM | 0.1115 | 0.1235 | 0.0000 | 0.902 |
| debate | MixedLM | 0.1102 | 0.0543 | 0.0704 | 2.031 |
| fp | ANOVA-MoM | 0.0181 | 0.2076 | 0.0000 | 0.087 |
| fp | MixedLM | 0.0171 | 0.1277 | 0.0809 | 0.134 |

**Faktor debate/FP (ANOVA):** 10.36
**Faktor debate/FP (MixedLM):** 15.21

> **Methoden-Sensitivitaet:** Der Faktor und die debate-Klassifikation haengen von der Schaetzmethode ab. MixedLM (trennt Within-Zellen-Rauschen von echter Topik-Varianz) gibt debate charge-dominiert (2.03) + Faktor ~15; die naive Method-of-Moments-Zerlegung gibt debate ~ausgeglichen (~0.9) + Faktor ~10. Robust ueber beide Methoden ist nur die QUALITATIVE Inversion (FP staerker topik-getrieben als debate), NICHT der praezise Faktor.
