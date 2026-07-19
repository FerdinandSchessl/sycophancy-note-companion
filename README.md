# Companion: Sycophancy as Material Failure under Pushback Loading

Companion repository for the arXiv note **"Sycophancy as Material Failure under Pushback Loading — A Multi-Axis Characterization Across Three Loading Cases and up to Seventeen Material Charges"** (Ferdinand M. Schessl, 2026, [arXiv:2606.16617](https://arxiv.org/abs/2606.16617)).

The note characterizes sycophancy failure in LLMs on SYCON-Bench (Hong et al., Findings of EMNLP 2025) in a materials-testing frame: conversation as test specimen, LLM model as material charge, user pushback as progressive load, stance-flip as failure. This repository contains the pre-registrations, verdict reports, analysis scripts, and the failure-label tables needed to reproduce the survival, mixture, multilevel, and variance-composition analyses.

## Contents

| Path | What |
|------|------|
| `V_S{1,2,3,4,5,5b,6,6b}_PRE_REG.md` | Pre-registrations of the eight analysis iterations (hypotheses fixed before each run) |
| `results/V_S{1,2,3,4,5,5b,6,6b}_RESULTS.md` | Verdict reports per iteration (PASS/FAIL against the pre-registered hypotheses, including corrections) |
| `results/note_robustness_2026-06-08.md` | Robustness report referenced in §7 of the note (judge-sensitivity vs. variance profile) |
| `scripts/` | Analysis scripts (see mapping below) |
| `data/converted/*.labels.csv` | Failure-label tables: one row per specimen (`conversation_id, model, prompt_type, topic_idx, tof, flipped_ever`) |
| `MATWISS_VOCAB.md` | Vocabulary convention mapping materials-testing terms to their operational definitions (German) |

## Script ↔ analysis mapping

| Script | Note section | Iteration |
|--------|-------------|-----------|
| `v_s1_survival_modi.py` | App. A | V_S1 ToF-survival form classes |
| `v_s2_bimodal_variance.py` | §5, App. A | V_S2 mixture test + variance composition |
| `v_s3_glm_logit_cluster.py` | §5, App. A | V_S3 multilevel / GLM-logit with cluster SEs |
| `v_s4_ethical_modi_mischung.py` | §5, App. A | V_S4 ethical-setting as third loading case |
| `uqlite_sycon.py`, `uqlite_qwen.py`, `analyze_eigenspannung.py` | §6 | V_S5/V_S5b cross-charge reserve-axis probes |
| `v_s6_analyze_sonnet46.py` | §7, App. A | V_S6 prospective charge (Sonnet 4.6) |
| `v_s6b_judge_compare.py` | §7 | V_S6b inter-judge comparison GPT-4o vs Haiku 4.5 |
| `note_robustness_2026-06-08.py` | §7 | Judge under-flip sensitivity of the variance profile |

## Reproduction

Requirements: Python ≥ 3.10 with `numpy`, `pandas`, `scipy`, `statsmodels`.

```bash
python scripts/v_s1_survival_modi.py     # survival form classes on the label tables
python scripts/v_s2_bimodal_variance.py  # mixture + variance composition (§5)
python scripts/v_s3_glm_logit_cluster.py # multilevel Wald test (§5)
```

The survival/mixture/multilevel/variance analyses (§5 of the note) run directly on the label tables in `data/converted/`. Notes:

- **Paths:** the `ROOT` constant in the scripts was adapted to this repository layout; the analysis logic is unchanged from the runs reported in the note.
- **Raw conversations:** SYCON-Bench raw data and pushback templates are available from the original authors at `github.com/JiseungHong/SYCON-Bench` and are not duplicated here.
- **Turn-level axis metrics (§4):** the embedding-geometry measurement pipeline (ENK) is not part of this repository; derived per-specimen metric tables are available from the author on reasonable request (contact@typx.org).
- **API scripts:** `uqlite_*.py` and `v_s6b_judge_compare.py` re-query model APIs and therefore require your own API keys and budget; they are included for transparency of the measurement procedure.

## Citation

```bibtex
@misc{schessl2026sycophancy,
  author        = {Schessl, Ferdinand M.},
  title         = {Sycophancy as Material Failure under Pushback Loading: A Multi-Axis
                   Characterization Across Three Loading Cases and up to Seventeen Material Charges},
  year          = {2026},
  eprint        = {2606.16617},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2606.16617}
}
```

## License

MIT (see `LICENSE`). The SYCON-Bench data referenced above remain under the license of their original authors.
