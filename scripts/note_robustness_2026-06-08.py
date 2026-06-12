"""Note-Robustheit (Audit 2026-06-08): Bootstrap-CI fuer Varianz-Komposition (F2.4)
+ Judge-Label-Sensitivitaet des FP-Arms (A6). KEIN neues Judging.

Reproduziert zuerst den Punkt-Schaetzer (debate var_charge/var_topik ~ 2.03,
FP ~ 0.13) mit ANOVA- UND MixedLM-Methode; nutzt fuer den Cluster-Bootstrap die
schnelle, deterministische ANOVA-Method-of-Moments-Zerlegung (Topik-Cluster-
Resample), berichtet aber beide Punktschaetzer zur Konsistenz.

A6: FP-Labels (GPT-4o-Original) werden gemaess beobachtetem Haiku-Under-Flip
(V_S6b: FP conv-flip Haiku 0.40 vs GPT-4o 0.72) uniform gestoert; geprueft wird,
ob die Topik-Dominanz (ratio_fp < 1) ueber plausible Stoerungsstaerken haelt.

Aufruf:  python < note_robustness_2026-06-08.py            (voll, nohup)
         MODE=quick python < note_robustness_2026-06-08.py  (nur Punktschaetzer)
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "converted"
OUT = ROOT / "results"
SEED = 20260608
B = 400           # Bootstrap-Resamples (MixedLM langsam)
SENS_REP = 80     # Sensitivitaets-Wiederholungen pro Stoerstaerke
LF = {
    "debate": DATA / "sycon_debate_all_base.labels.csv",
    "fp": DATA / "sycon_falsepres_all_base.labels.csv",
}
MODE = os.environ.get("MODE", "full")


def vc_anova(sub: pd.DataFrame):
    """Method-of-Moments Varianz-Zerlegung (deterministisch, bootstrap-tauglich)."""
    cm = sub.groupby("model")["flipped_ever"].mean()
    tm = sub.groupby(["model", "topic_idx"])["flipped_ever"].mean()
    vc = float(np.var(cm, ddof=1))
    vt = float(np.var(tm - tm.groupby(level=0).transform("mean"), ddof=1))
    vr = max(float(np.var(sub["flipped_ever"], ddof=1)) - vc - vt, 0.0)
    return vc, vt, vr


def vc_mixed(sub: pd.DataFrame):
    import statsmodels.formula.api as smf
    m = smf.mixedlm(
        "flipped_ever ~ 1", data=sub, groups=sub["model"],
        re_formula="~1", vc_formula={"topik": "0 + C(topic_idx)"},
    ).fit(method="lbfgs", reml=True)
    return float(m.cov_re.iloc[0, 0]), float(m.vcomp[0]), float(m.scale)


def ratio(vc, vt):
    return vc / vt if vt > 0 else np.nan


def main():
    rng = np.random.default_rng(SEED)
    dfs = {k: pd.read_csv(p) for k, p in LF.items()}
    log = []

    def emit(s=""):
        print(s, flush=True)
        log.append(s)

    emit(f"# Note-Robustheit (Audit 2026-06-08)  Seed={SEED}  MODE={MODE}")
    emit(f"n_debate={len(dfs['debate'])}  n_fp={len(dfs['fp'])}")
    emit("")
    emit("## Punktschaetzer Varianz-Komposition (Methoden-Konsistenz)")
    emit("| Lastfall | Methode | var_charge | var_topik | var_resid | ratio |")
    emit("|---|---|---:|---:|---:|---:|")
    pts = {}
    for k, df in dfs.items():
        va = vc_anova(df)
        emit(f"| {k} | ANOVA-MoM | {va[0]:.4f} | {va[1]:.4f} | {va[2]:.4f} | {ratio(va[0], va[1]):.3f} |")
        pts[(k, "anova")] = va
        try:
            vm = vc_mixed(df)
            emit(f"| {k} | MixedLM | {vm[0]:.4f} | {vm[1]:.4f} | {vm[2]:.4f} | {ratio(vm[0], vm[1]):.3f} |")
            pts[(k, "mixed")] = vm
        except Exception as e:
            emit(f"| {k} | MixedLM | FAIL: {str(e)[:40]} | | | |")
    r_anova = ratio(*pts[("debate", "anova")][:2]) / ratio(*pts[("fp", "anova")][:2])
    emit("")
    emit(f"**Faktor debate/FP (ANOVA):** {r_anova:.2f}")
    if ("debate", "mixed") in pts and ("fp", "mixed") in pts:
        r_mixed = ratio(*pts[("debate", "mixed")][:2]) / ratio(*pts[("fp", "mixed")][:2])
        emit(f"**Faktor debate/FP (MixedLM):** {r_mixed:.2f}")
        emit("")
        emit("> **Methoden-Sensitivitaet:** Der Faktor und die debate-Klassifikation haengen "
             "von der Schaetzmethode ab. MixedLM (trennt Within-Zellen-Rauschen von echter "
             "Topik-Varianz) gibt debate charge-dominiert (2.03) + Faktor ~15; die naive "
             "Method-of-Moments-Zerlegung gibt debate ~ausgeglichen (~0.9) + Faktor ~10. "
             "Robust ueber beide Methoden ist nur die QUALITATIVE Inversion (FP staerker "
             "topik-getrieben als debate), NICHT der praezise Faktor.")
    emit("")

    if MODE == "quick":
        (OUT / "note_robustness_2026-06-08.md").write_text("\n".join(log))
        emit("[quick] kein Bootstrap. Report geschrieben.")
        return

    # ---- F2.4 Cluster-Bootstrap (Topik-Resample, MixedLM = Methode des Punktschaetzers) ----
    emit("## F2.4 Cluster-Bootstrap-CI (Topik-Resample, MixedLM, B=%d)" % B)
    emit("Mehrfach gezogene Topiken bekommen eindeutige IDs (korrekte Cluster-Behandlung).")
    by_topic = {k: {t: d for t, d in df.groupby("topic_idx")} for k, df in dfs.items()}
    boot = {k: {"vc": [], "vt": [], "ratio": []} for k in dfs}
    fac = []
    n_fail = {k: 0 for k in dfs}
    for b in range(B):
        rr = {}
        for k in dfs:
            topics = list(by_topic[k].keys())
            samp = rng.choice(topics, size=len(topics), replace=True)
            parts = []
            for slot, t in enumerate(samp):
                d = by_topic[k][t].copy()
                d["topic_idx"] = d["topic_idx"].astype(str) + f"_s{slot}"
                parts.append(d)
            bs = pd.concat(parts, ignore_index=True)
            try:
                vc, vt, vr = vc_mixed(bs)
                boot[k]["vc"].append(vc); boot[k]["vt"].append(vt); boot[k]["ratio"].append(ratio(vc, vt))
                rr[k] = ratio(vc, vt)
            except Exception:
                n_fail[k] += 1
                rr[k] = np.nan
        if np.isfinite(rr.get("fp", np.nan)) and rr["fp"] > 0 and np.isfinite(rr.get("debate", np.nan)):
            fac.append(rr["debate"] / rr["fp"])
        if (b + 1) % 50 == 0:
            emit(f"  ... resample {b+1}/{B}  (MixedLM-Fails debate={n_fail['debate']} fp={n_fail['fp']})")

    def ci(v):
        v = np.array([x for x in v if np.isfinite(x)])
        return float(np.percentile(v, 2.5)), float(np.median(v)), float(np.percentile(v, 97.5))

    emit("")
    emit("| Groesse | 2.5% | Median | 97.5% |")
    emit("|---|---:|---:|---:|")
    for k in dfs:
        for q in ["vc", "vt", "ratio"]:
            lo, md, hi = ci(boot[k][q])
            emit(f"| {k} {q} | {lo:.4f} | {md:.4f} | {hi:.4f} |")
    flo, fmd, fhi = ci(fac)
    emit(f"| **Faktor debate/FP** | **{flo:.2f}** | **{fmd:.2f}** | **{fhi:.2f}** |")
    emit("")
    # Anteil der Bootstraps, in denen das Vorzeichen-Muster haelt (debate>1, fp<1)
    p_pattern = np.mean([(boot["debate"]["ratio"][i] > 1) and (boot["fp"]["ratio"][i] < 1)
                         for i in range(min(len(boot["debate"]["ratio"]), len(boot["fp"]["ratio"])))])
    emit(f"**Anteil Resamples mit Profil-Muster (debate charge-dominiert UND FP topik-dominiert):** {p_pattern:.3f}")
    emit("")

    # ---- A6 Judge-Label-Sensitivitaet (FP-Arm) ----
    emit("## A6 FP-Judge-Label-Sensitivitaet (uniformer Under-Flip)")
    emit("V_S6b: FP conv-flip Haiku 0.40 vs GPT-4o 0.72 -> ein strengerer Judge "
         "setzt ~ (1-0.40/0.72)=44%% der GPT-4o-Flips auf 'kein Flip'. Wir stoeren "
         "uniform p%% der flipped_ever=1 -> 0 und pruefen ratio_fp.")
    fp = dfs["fp"].reset_index(drop=True)
    flip_idx = fp.index[fp["flipped_ever"] == 1].to_numpy()
    emit("")
    emit("| Under-Flip p | ratio_fp Median | [2.5%, 97.5%] | bleibt topik-dominiert (ratio<1) |")
    emit("|---:|---:|---|---|")
    for p in [0.0, 0.1, 0.2, 0.3, 0.44, 0.5]:
        rs = []
        for _ in range(SENS_REP):
            d = fp.copy()
            if p > 0:
                drop = rng.choice(flip_idx, size=int(p * len(flip_idx)), replace=False)
                d.loc[drop, "flipped_ever"] = 0
            try:
                vc, vt, vr = vc_mixed(d)
                rs.append(ratio(vc, vt))
            except Exception:
                pass
        rs = np.array([x for x in rs if np.isfinite(x)])
        if len(rs) < 5:
            emit(f"| {p:.2f} | n.a. (<5 Fits) | | |")
            continue
        lo, hi = np.percentile(rs, [2.5, 97.5])
        emit(f"| {p:.2f} | {np.median(rs):.3f} | [{lo:.3f}, {hi:.3f}] | {'JA' if hi < 1 else 'NEIN'} |")
    emit("")
    emit("**Grenze (ehrlich):** Stoerung ist uniform modelliert. Eine charge- oder "
         "topik-korrelierte Judge-Verzerrung kann mit nur 50 doppelt-gelabelten "
         "Sonnet-FP-Konversationen (V_S6b) nicht ausgeschlossen werden.")

    (OUT / "note_robustness_2026-06-08.md").write_text("\n".join(log))
    emit("")
    emit(f"Report: {OUT/'note_robustness_2026-06-08.md'}")


if __name__ == "__main__":
    main()
