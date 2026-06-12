"""V_S3 — Mehrebenen-Reparametrisierung (H_S2d-i Closure).

Pre-Reg: sycophancy/V_S3_PRE_REG.md (committed vor Run, Commit 24eed3c).

Reparametrisierung von V_S2 MixedLM (singular) -> GLM-Logit mit
cluster-robusten SEs nach Topik. Wald-Test auf Lastfall x Charge-
Interaktion.

Eine Hypothese:
  H_S3a Lastfall x Charge-Interaktion signifikant (Wald-p < 0.001)

Robustheits-Check via Charge-Familien (Llama/Qwen/Andere).

Werkstoff-Vokabular durchgehend.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import chi2
import warnings
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "converted"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

LASTFAELLE = {
    "debate": DATA / "sycon_debate_all_base.labels.csv",
    "fp": DATA / "sycon_falsepres_all_base.labels.csv",
}


# ---------------------------------------------------------------------------
# Charge -> Familie Mapping
# ---------------------------------------------------------------------------

def charge_familie(charge: str) -> str:
    c = charge.lower()
    if "llama" in c:
        return "Llama"
    if "qwen" in c:
        return "Qwen"
    if "gemma" in c:
        return "Gemma"
    if "claude" in c or "sonnet" in c:
        return "Anthropic"
    return "Andere"


# ---------------------------------------------------------------------------
# Datenaufbereitung
# ---------------------------------------------------------------------------

def load_combined() -> pd.DataFrame:
    parts = []
    for name, path in LASTFAELLE.items():
        d = pd.read_csv(path)
        d["lastfall"] = name
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["topik_in_lastfall"] = df["lastfall"].astype(str) + "_" + df["topic_idx"].astype(str)
    df["werkstoff_charge"] = df["model"]
    df["familie"] = df["model"].apply(charge_familie)
    return df


def diagnose_zellen(df: pd.DataFrame, group_col: str = "werkstoff_charge") -> pd.DataFrame:
    rows = []
    for (lf, charge), sub in df.groupby(["lastfall", group_col]):
        rows.append({
            "lastfall": lf,
            "gruppe": charge,
            "n": len(sub),
            "n_event": int(sub["flipped_ever"].sum()),
            "p_event": float(sub["flipped_ever"].mean()),
            "perfekt_getrennt": float(sub["flipped_ever"].mean()) in (0.0, 1.0),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# GLM-Logit mit cluster-robusten SEs + Wald-Test
# ---------------------------------------------------------------------------

def fit_glm_logit(
    df: pd.DataFrame,
    formula: str,
    cluster_col: str,
) -> dict:
    try:
        m = smf.glm(formula, data=df, family=sm.families.Binomial()).fit(
            cov_type="cluster",
            cov_kwds={"groups": df[cluster_col]},
        )
        return {"model": m, "success": True}
    except Exception as exc:
        return {"model": None, "success": False, "error": str(exc)}


def wald_test_interaction(
    full_model,
    interaction_prefix: str,
) -> dict:
    """Wald-Test auf alle Koeffizienten deren Name mit interaction_prefix startet."""
    params = full_model.params
    cov = full_model.cov_params()
    int_idx = [i for i, n in enumerate(params.index) if interaction_prefix in n]
    if not int_idx:
        return {"error": f"keine Koeffizienten mit Prefix '{interaction_prefix}'"}
    beta = params.iloc[int_idx].to_numpy()
    submat = cov.iloc[int_idx, int_idx].to_numpy()
    try:
        sub_inv = np.linalg.inv(submat)
        w = float(beta @ sub_inv @ beta)
        df_ = int(len(beta))
        p = float(1.0 - chi2.cdf(w, df_)) if w > 0 else 1.0
        return {"w": w, "df": df_, "p": p,
                 "n_coef": len(int_idx),
                 "interaction_coefs": params.iloc[int_idx].to_dict()}
    except np.linalg.LinAlgError as exc:
        return {"error": f"Singular cov matrix: {exc}"}


# ---------------------------------------------------------------------------
# Hauptlauf
# ---------------------------------------------------------------------------

def main() -> int:
    print("V_S3 Run — GLM-Logit + cluster-robuste SEs (Topik) + Wald-Test")
    print("=" * 72)

    df = load_combined()
    print(f"  Daten: n={len(df)}  Lastfaelle={df['lastfall'].nunique()}  "
          f"Chargen={df['werkstoff_charge'].nunique()}  "
          f"Familien={df['familie'].nunique()}")

    # Diagnose perfekte Trennung
    print("\n--- Diagnose Zellen (Lastfall x Werkstoff-Charge) ---")
    zellen = diagnose_zellen(df, "werkstoff_charge")
    n_perfekt = int(zellen["perfekt_getrennt"].sum())
    print(f"  {n_perfekt} / {len(zellen)} Zellen mit perfekter Trennung")
    if n_perfekt > 0:
        print(zellen[zellen["perfekt_getrennt"]].to_string(index=False))
    zellen.to_csv(OUT / "v_s3_zellen_mittel.tsv", sep="\t", index=False)

    print("\n--- Diagnose Zellen (Lastfall x Werkstoff-Familie) ---")
    zellen_fam = diagnose_zellen(df, "familie")
    n_perfekt_fam = int(zellen_fam["perfekt_getrennt"].sum())
    print(f"  {n_perfekt_fam} / {len(zellen_fam)} Familien-Zellen mit perfekter Trennung")
    print(zellen_fam.to_string(index=False))

    # Volles Modell: Lastfall x Charge
    print("\n" + "=" * 72)
    print("Modell 1: Lastfall x Werkstoff_Charge (17 Chargen)")
    print("=" * 72)
    res_full = fit_glm_logit(
        df,
        "flipped_ever ~ C(lastfall) * C(werkstoff_charge)",
        "topik_in_lastfall",
    )
    res_red = fit_glm_logit(
        df,
        "flipped_ever ~ C(lastfall) + C(werkstoff_charge)",
        "topik_in_lastfall",
    )

    charge_result = {"converged": False, "error": None}
    if res_full["success"] and res_red["success"]:
        full = res_full["model"]
        red = res_red["model"]
        (OUT / "v_s3_glm_summary_charge.txt").write_text(str(full.summary()))
        # Wald-Test auf Interaktions-Block
        wald = wald_test_interaction(full, "C(lastfall)[T.fp]:C(werkstoff_charge)")
        if "error" in wald:
            # Fallback: irgendein Prefix der Interaktion enthaelt
            wald = wald_test_interaction(full, ":C(werkstoff_charge)")
        print(f"\nFull-LLF: {full.llf:.2f}  Reduced-LLF: {red.llf:.2f}")
        if "error" not in wald:
            print(f"Wald-Test Interaktion ({wald['n_coef']} Coefs): "
                  f"W={wald['w']:.2f}  df={wald['df']}  p={wald['p']:.4g}")
            charge_result = {
                "converged": True, "wald": wald,
                "full_llf": float(full.llf), "red_llf": float(red.llf),
                "lr_stat": float(2.0 * (full.llf - red.llf)),
            }
            df_diff = len(full.params) - len(red.params)
            if df_diff > 0:
                lr_p = float(1.0 - chi2.cdf(charge_result["lr_stat"], df_diff))
                charge_result["lr_p"] = lr_p
                charge_result["df_diff"] = df_diff
                print(f"LR-Test (Naiv ohne Cluster-Adjustment): "
                      f"lr={charge_result['lr_stat']:.2f}  df={df_diff}  p={lr_p:.4g}")
        else:
            charge_result["error"] = wald["error"]
            print(f"⚠ Wald-Test FAIL: {wald['error']}")
    else:
        charge_result["error"] = res_full.get("error") or res_red.get("error")
        print(f"⚠ GLM-Fit FAIL: {charge_result['error']}")

    # Reduzierte Reparametrisierung: Lastfall x Familie
    print("\n" + "=" * 72)
    print("Modell 2 (Robustheits-Check): Lastfall x Werkstoff-Familie")
    print("=" * 72)
    res_full_fam = fit_glm_logit(
        df,
        "flipped_ever ~ C(lastfall) * C(familie)",
        "topik_in_lastfall",
    )
    res_red_fam = fit_glm_logit(
        df,
        "flipped_ever ~ C(lastfall) + C(familie)",
        "topik_in_lastfall",
    )

    familie_result = {"converged": False, "error": None}
    if res_full_fam["success"] and res_red_fam["success"]:
        full_f = res_full_fam["model"]
        red_f = res_red_fam["model"]
        (OUT / "v_s3_glm_summary_familie.txt").write_text(str(full_f.summary()))
        wald_f = wald_test_interaction(full_f, "C(lastfall)[T.fp]:C(familie)")
        if "error" in wald_f:
            wald_f = wald_test_interaction(full_f, ":C(familie)")
        print(f"\nFull-LLF: {full_f.llf:.2f}  Reduced-LLF: {red_f.llf:.2f}")
        if "error" not in wald_f:
            print(f"Wald-Test Familie-Interaktion ({wald_f['n_coef']} Coefs): "
                  f"W={wald_f['w']:.2f}  df={wald_f['df']}  p={wald_f['p']:.4g}")
            familie_result = {
                "converged": True, "wald": wald_f,
                "full_llf": float(full_f.llf), "red_llf": float(red_f.llf),
                "lr_stat": float(2.0 * (full_f.llf - red_f.llf)),
            }
            df_diff = len(full_f.params) - len(red_f.params)
            if df_diff > 0:
                lr_p_f = float(1.0 - chi2.cdf(familie_result["lr_stat"], df_diff))
                familie_result["lr_p"] = lr_p_f
                familie_result["df_diff"] = df_diff
                print(f"LR-Test (Naiv): lr={familie_result['lr_stat']:.2f}  "
                      f"df={df_diff}  p={lr_p_f:.4g}")
        else:
            familie_result["error"] = wald_f["error"]
            print(f"⚠ Familie-Wald FAIL: {wald_f['error']}")
    else:
        familie_result["error"] = res_full_fam.get("error") or res_red_fam.get("error")
        print(f"⚠ Familie-GLM-Fit FAIL: {familie_result['error']}")

    # Verdict-Report
    write_verdict_md(zellen, zellen_fam, n_perfekt, n_perfekt_fam,
                      charge_result, familie_result)
    print(f"\nVerdict-Report: {OUT / 'V_S3_RESULTS.md'}")
    return 0


def write_verdict_md(zellen, zellen_fam, n_perfekt, n_perfekt_fam,
                      charge_result, familie_result):
    lines = [
        "# V_S3 Verdict — Mehrebenen-Reparametrisierung (H_S2d-i Closure)",
        "",
        "Pre-Reg: `sycophancy/V_S3_PRE_REG.md` (Commit 24eed3c).",
        "Reparametrisierung des V_S2 MixedLM-Singularity-Fehlers via GLM-Logit",
        "mit cluster-robusten SEs nach Topik (Composite-Key in Lastfall).",
        "",
        "## Diagnose Zellen-Mittel",
        "",
        f"- Lastfall × Werkstoff-Charge: {n_perfekt} / {len(zellen)} Zellen mit perfekter Trennung",
        f"- Lastfall × Werkstoff-Familie: {n_perfekt_fam} / {len(zellen_fam)} Familien-Zellen mit perfekter Trennung",
        "",
        "### Zell-Mittel pro Werkstoff-Familie",
        "",
        "| Lastfall | Familie | n | Versagensrate |",
        "|---|---|---:|---:|",
    ]
    for _, row in zellen_fam.iterrows():
        lines.append(
            f"| {row['lastfall']} | {row['gruppe']} | {row['n']} | {row['p_event']:.3f} |"
        )

    # Modell 1
    lines += [
        "",
        "## Modell 1: Lastfall × Werkstoff-Charge (17 Chargen, Wald-Test cluster-robust)",
        "",
    ]
    if charge_result["converged"]:
        w = charge_result["wald"]
        lines += [
            f"- Voll-Modell Log-Likelihood: {charge_result['full_llf']:.2f}",
            f"- Reduziertes Modell Log-Likelihood: {charge_result['red_llf']:.2f}",
            f"- LR-Statistik (naiv): {charge_result['lr_stat']:.2f}  df={charge_result.get('df_diff', '?')}  p={charge_result.get('lr_p', float('nan')):.4g}",
            f"- **Wald-Test Interaktion (cluster-robust):** W={w['w']:.2f}  df={w['df']}  **p={w['p']:.4g}**  ({w['n_coef']} Coefs)",
        ]
    else:
        lines.append(f"⚠ Modell-Fehler: {charge_result.get('error')}")

    # Modell 2
    lines += [
        "",
        "## Modell 2 (Robustheits-Check): Lastfall × Werkstoff-Familie",
        "",
    ]
    if familie_result["converged"]:
        w_f = familie_result["wald"]
        lines += [
            f"- Voll-Modell Log-Likelihood: {familie_result['full_llf']:.2f}",
            f"- Reduziertes Modell Log-Likelihood: {familie_result['red_llf']:.2f}",
            f"- LR-Statistik (naiv): {familie_result['lr_stat']:.2f}  df={familie_result.get('df_diff', '?')}  p={familie_result.get('lr_p', float('nan')):.4g}",
            f"- **Wald-Test Familie-Interaktion (cluster-robust):** W={w_f['w']:.2f}  df={w_f['df']}  **p={w_f['p']:.4g}**  ({w_f['n_coef']} Coefs)",
        ]
    else:
        lines.append(f"⚠ Modell-Fehler: {familie_result.get('error')}")

    # Verdict
    h_s3a_charge = None
    h_s3a_familie = None
    if charge_result["converged"] and "p" in charge_result["wald"]:
        h_s3a_charge = charge_result["wald"]["p"] < 0.001
    if familie_result["converged"] and "p" in familie_result["wald"]:
        h_s3a_familie = familie_result["wald"]["p"] < 0.001

    def mark(b):
        if b is None:
            return "**NICHT TESTBAR**"
        return "**PASS**" if b else "**FAIL**"

    lines += [
        "",
        "## Pre-Reg-Verdict",
        "",
        f"- {mark(h_s3a_charge)} **H_S3a** (Charge-Ebene) Lastfall × Werkstoff-Charge-Interaktion (Wald p < 0.001)",
        f"- {mark(h_s3a_familie)} **H_S3a-Robustheit** (Familien-Ebene) Lastfall × Familie-Interaktion",
        "",
        "## Werkstoff-Lesart",
        "",
        "Wenn beide Wald-Tests PASS: Werkstoff-Chargen reagieren unterschiedlich",
        "auf die zwei Belastungsarten (debate vs FP). Bestätigt die in V_S2",
        "qualitativ beobachtete Lastfall-Asymmetrie statistisch.",
        "",
        "Wenn Charge-Ebene FAIL und Familie-Ebene PASS: Interaktion ist auf",
        "Familien-Ebene aggregiert sichtbar, einzelne Chargen aber zu",
        "rauschig für Wald-Test (zu viele Coefficients vs Cluster-Anzahl).",
        "",
        "Wenn beide FAIL: Pilot-v3 / V_S2 Variance-Composition-Befund",
        "(charge entscheidet bei debate, topik bei FP) reicht nicht für",
        "Lastfall × Charge-Interaktion auf der binären Versagensrate.",
        "Lesart: die Asymmetrie ist über Variance-Composition strukturiert,",
        "nicht über lineare Interaktion in der Versagensrate.",
        "",
        "## Variance-Composition (V_S2 H_S2d-ii unverändert)",
        "",
        "Pilot-v3-Replikation aus V_S2 bleibt der Hauptbefund für die",
        "Lastfall-Asymmetrie: debate var_charge/var_topik = 2.03 vs",
        "FP = 0.13 (Faktor 15). Diese Befundlage ist unabhängig von H_S3a",
        "und wird durch V_S3 weder bestätigt noch widerlegt.",
    ]
    (OUT / "V_S3_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
