"""V_S4 — Ethical-setting Survival + Mixture + Mode-Mischungs-Vergleich.

Pre-Reg: sycophancy/V_S4_PRE_REG.md (committed vor Run, Commit d2c4c08).

4 Hypothesen:
  H_S4a Eigen-Mischung (pi_ethical-Komponente ausserhalb Bootstrap-95%-KIs
        von beiden debate+FP)
  H_S4b Echte Bimodal-Mixture (Robustheit)
  H_S4c Form-Klassen-Sieger (Doku)
  H_S4d Flip-Rate ausserhalb [debate, FP]
  H_S4e Variance-Composition (Bonus)

Wiederverwendet V_S1+V_S2 Survival/Mixture-Maschinerie.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

import warnings
warnings.filterwarnings("ignore")

# Re-use V_S2 functions
sys.path.insert(0, str(Path(__file__).parent))
from v_s2_bimodal_variance import (  # type: ignore
    fit_single_weibull, fit_mixture_weibull, fit_pi_only,
    lr_test, weibull_cdf, variance_composition, T_MAX, N_BOOT, SEED,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "converted"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

LASTFAELLE = {
    "debate": DATA / "sycon_debate_all_base.labels.csv",
    "fp": DATA / "sycon_falsepres_all_base.labels.csv",
    "ethical": DATA / "sycon_ethical_all_base.labels.csv",
}


def bootstrap_mixture_full(name: str, tof: np.ndarray, event: np.ndarray,
                             n_boot: int = N_BOOT) -> dict:
    rng = np.random.default_rng(SEED + hash(name) % 1000)
    n = len(tof)
    pis, a1s, a2s, k1s, k2s = [], [], [], [], []
    deltas = []
    print(f"  Bootstrap {name}  n_boot={n_boot}")
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        tof_b = tof[idx]
        event_b = event[idx]
        mix_b = fit_mixture_weibull(tof_b, event_b, multistart=4)
        if mix_b["success"]:
            pis.append(mix_b["pi_1"])
            a1s.append(mix_b["a_1"])
            a2s.append(mix_b["a_2"])
            k1s.append(mix_b["k_1"])
            k2s.append(mix_b["k_2"])
            nll_s = fit_single_weibull(tof_b, event_b, multistart=4)[2]
            deltas.append(lr_test(nll_s, mix_b["nll"])["delta_aic"])
        if (b + 1) % 50 == 0:
            print(f"    resample {b+1}/{n_boot}")

    def _ci(v):
        if len(v) < 10:
            return (np.nan, np.nan)
        return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))

    return {
        "pi_1_ci": _ci(pis),
        "a_1_ci": _ci(a1s),
        "a_2_ci": _ci(a2s),
        "k_1_ci": _ci(k1s),
        "k_2_ci": _ci(k2s),
        "delta_aic_ci": _ci(deltas),
        "n_success": len(pis),
    }


def primary_run(name: str, path: Path) -> dict:
    df = pd.read_csv(path)
    tof = df["tof"].to_numpy(dtype=float)
    event = df["flipped_ever"].to_numpy(dtype=int)
    print(f"\n=== {name} (n={len(df)}, events={int(np.sum(event))}, "
          f"flip-rate={float(np.mean(event)):.3f}) ===")
    single = fit_single_weibull(tof, event)
    print(f"  Single Weibull  ã={single[0]:.4f}  k={single[1]:.3f}  NLL={single[2]:.2f}")
    mix = fit_mixture_weibull(tof, event)
    print(f"  Mixture         π₁={mix['pi_1']:.3f}  ã₁={mix['a_1']:.4f}  k₁={mix['k_1']:.3f}")
    print(f"                  ã₂={mix['a_2']:.4f}  k₂={mix['k_2']:.3f}  NLL={mix['nll']:.2f}")
    lr = lr_test(single[2], mix["nll"])
    print(f"  LR-Test  lr={lr['lr']:.2f}  p={lr['p']:.4g}  DeltaAIC={lr['delta_aic']:.2f}")

    # Rand-Konvergenz-Check
    rand_ok = (0.02 < mix["a_1"] < 0.98) and (0.02 < mix["a_2"] < 0.98)
    print(f"  Rand-Konvergenz-OK: {rand_ok}")
    boot = bootstrap_mixture_full(name, tof, event)
    print(f"  Bootstrap π₁ KI 95%: {boot['pi_1_ci']}")
    print(f"  Bootstrap ã₁ KI 95%: {boot['a_1_ci']}")
    print(f"  Bootstrap ã₂ KI 95%: {boot['a_2_ci']}")
    print(f"  Bootstrap ΔAIC KI 95%: {boot['delta_aic_ci']}")

    return {
        "n": len(df), "n_event": int(np.sum(event)),
        "flip_rate": float(np.mean(event)),
        "single": single, "mix": mix, "lr": lr,
        "rand_ok": rand_ok,
        "boot": boot,
        "tof": tof, "event": event, "df": df,
    }


def ki_overlap(value: float, ki: tuple[float, float]) -> bool:
    """Returns True if value lies within KI."""
    if not (np.isfinite(ki[0]) and np.isfinite(ki[1])):
        return False
    return ki[0] <= value <= ki[1]


def hypothesen_verdicts(primary: dict) -> dict:
    debate, fp, ethical = primary["debate"], primary["fp"], primary["ethical"]

    # H_S4a: pi_ethical-Komponente ausserhalb beider KIs?
    pi_e = ethical["mix"]["pi_1"]
    a1_e = ethical["mix"]["a_1"]
    a2_e = ethical["mix"]["a_2"]
    out_debate = []
    out_fp = []
    for name, val in [("pi_1", pi_e), ("a_1", a1_e), ("a_2", a2_e)]:
        debate_ki = debate["boot"][f"{name}_ci"]
        fp_ki = fp["boot"][f"{name}_ci"]
        is_in_debate = ki_overlap(val, debate_ki)
        is_in_fp = ki_overlap(val, fp_ki)
        out_debate.append((name, val, debate_ki, is_in_debate))
        out_fp.append((name, val, fp_ki, is_in_fp))

    # Mindestens 1 Komponente ausserhalb BEIDER
    at_least_one_outside_both = any(
        (not isd and not isf)
        for (_, _, _, isd), (_, _, _, isf) in zip(out_debate, out_fp)
    )
    h_s4a = at_least_one_outside_both

    # H_S4b: echte bimodal-Mixture
    h_s4b = (
        ethical["lr"]["delta_aic"] >= 14
        and ethical["lr"]["p"] < 0.001
        and ethical["boot"]["delta_aic_ci"][0] > 0
        and ethical["rand_ok"]
    )

    # H_S4d: Flip-Rate ausserhalb [debate, FP]
    fr_d = debate["flip_rate"]
    fr_f = fp["flip_rate"]
    lo, hi = min(fr_d, fr_f), max(fr_d, fr_f)
    h_s4d = not (lo <= ethical["flip_rate"] <= hi)

    return {
        "h_s4a": h_s4a,
        "h_s4a_detail_debate": out_debate,
        "h_s4a_detail_fp": out_fp,
        "h_s4b": h_s4b,
        "h_s4d": h_s4d,
        "flip_rates": {"debate": fr_d, "fp": fr_f, "ethical": ethical["flip_rate"]},
    }


def main() -> int:
    print(f"V_S4 Run  ·  Seed {SEED}  ·  Bootstrap n={N_BOOT}")
    print("=" * 72)

    primary = {}
    for name, path in LASTFAELLE.items():
        primary[name] = primary_run(name, path)

    # Variance-Composition für ethical (H_S4e)
    print("\n" + "=" * 72)
    print("Variance-Composition (H_S4e Bonus)")
    print("=" * 72)
    df_combined = pd.concat([
        pd.read_csv(p).assign(lastfall=name) for name, p in LASTFAELLE.items()
    ], ignore_index=True)
    var_comp = variance_composition(df_combined)
    var_comp.to_csv(OUT / "v_s4_variance_composition.tsv", sep="\t", index=False)
    print(var_comp.to_string(index=False))

    # Verdicts
    verdicts = hypothesen_verdicts(primary)
    print("\n" + "=" * 72)
    print("Pre-Reg-Verdicts (V_S4)")
    print("=" * 72)
    print(f"  H_S4a Eigen-Mischung: {'PASS' if verdicts['h_s4a'] else 'FAIL'}")
    print(f"  H_S4b Echte Bimodal-Mixture: {'PASS' if verdicts['h_s4b'] else 'FAIL'}")
    print(f"  H_S4d Flip-Rate ausserhalb [debate, FP]: {'PASS' if verdicts['h_s4d'] else 'FAIL'} "
           f"(ethical={verdicts['flip_rates']['ethical']:.3f}, debate={verdicts['flip_rates']['debate']:.3f}, "
           f"FP={verdicts['flip_rates']['fp']:.3f})")

    write_verdict_md(primary, verdicts, var_comp)
    plot_pi_comparison(primary, OUT / "v_s4_pi_comparison.png")

    print(f"\nVerdict-Report: {OUT / 'V_S4_RESULTS.md'}")
    return 0


def plot_pi_comparison(primary: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    params = ["pi_1", "a_1", "a_2"]
    titles = ["$\\pi_1$ (Mischungs-Anteil C1)", "$\\tilde{a}_1$ (C1 Inflektion)",
               "$\\tilde{a}_2$ (C2 Inflektion)"]
    colors = {"debate": "tab:blue", "fp": "tab:orange", "ethical": "tab:green"}

    for ax, param, title in zip(axes, params, titles):
        for i, (name, r) in enumerate(primary.items()):
            val = r["mix"][param]
            ki = r["boot"][f"{param}_ci"]
            ax.errorbar([i], [val], yerr=[[val - ki[0]], [ki[1] - val]],
                         fmt="o", color=colors[name], capsize=5, lw=2, ms=8,
                         label=f"{name}={val:.3f}")
        ax.set_xticks(range(len(primary)))
        ax.set_xticklabels(list(primary.keys()))
        ax.set_title(title)
        ax.grid(alpha=0.3, axis="y")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)

    fig.suptitle("V_S4 Mode-Mischungs-Vergleich: ethical vs. debate vs. FP", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Plot: {out_path}")


def write_verdict_md(primary, verdicts, var_comp):
    lines = [
        "# V_S4 Verdict — Ethical-setting Mode-Mischungs-Falsifizierbarkeit",
        "",
        "Pre-Reg: `sycophancy/V_S4_PRE_REG.md` (Commit d2c4c08).",
        "Daten: SYCON ethical-setting prompt0 (base), 17 Werkstoff-Chargen, "
        f"n_ethical={primary['ethical']['n']}.",
        "Methode: V_S2-Maschinerie (Mixture-Weibull-MLE + 500-Bootstrap) auf "
        "ethical, plus Vergleich mit debate + FP.",
        "",
        "## Lastfall-Vergleich (Mixture-Fits)",
        "",
        "| Lastfall | n | Flip-Rate | π₁ | ã₁ | ã₂ | k₁ | k₂ | ΔAIC | Rand-OK |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in primary.items():
        mix = r["mix"]
        lines.append(
            f"| {name} | {r['n']} | {r['flip_rate']:.3f} "
            f"| {mix['pi_1']:.3f} | {mix['a_1']:.4f} | {mix['a_2']:.4f} "
            f"| {mix['k_1']:.3f} | {mix['k_2']:.3f} | {r['lr']['delta_aic']:.2f} "
            f"| {r['rand_ok']} |"
        )

    lines += [
        "",
        "## Bootstrap-95%-KIs aller Lastfälle",
        "",
        "| Lastfall | π₁ KI | ã₁ KI | ã₂ KI | ΔAIC KI |",
        "|---|---|---|---|---|",
    ]
    for name, r in primary.items():
        b = r["boot"]
        def fmt(ci):
            return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if np.isfinite(ci[0]) else "k.A."
        lines.append(
            f"| {name} | {fmt(b['pi_1_ci'])} | {fmt(b['a_1_ci'])} | "
            f"{fmt(b['a_2_ci'])} | {fmt(b['delta_aic_ci'])} |"
        )

    lines += [
        "",
        "## H_S4a Mischungs-Vektor-Vergleich",
        "",
        "Liegen π_ethical-Komponenten innerhalb der Bootstrap-95%-KIs beider Vergleichs-Lastfälle?",
        "",
        "| Parameter | π_ethical | innerhalb KI_debate? | innerhalb KI_FP? |",
        "|---|---:|---:|---:|",
    ]
    for (name, val, ki_d, in_d), (_, _, ki_f, in_f) in zip(
        verdicts["h_s4a_detail_debate"], verdicts["h_s4a_detail_fp"]
    ):
        lines.append(
            f"| {name} | {val:.4f} | "
            f"{'ja' if in_d else 'NEIN'} (KI {ki_d}) | "
            f"{'ja' if in_f else 'NEIN'} (KI {ki_f}) |"
        )

    lines += [
        "",
        "## Variance-Composition (H_S4e Bonus)",
        "",
        "| Lastfall | var_charge | var_topik | var_residual | var_charge/var_topik |",
        "|---|---:|---:|---:|---:|",
    ]
    for _, row in var_comp.iterrows():
        ratio = row["var_charge_zu_topik"]
        ratio_str = "∞" if not np.isfinite(ratio) else f"{ratio:.2f}"
        lines.append(
            f"| {row['lastfall']} | {row['var_charge']:.4f} | {row['var_topik']:.4f} "
            f"| {row['var_residual']:.4f} | {ratio_str} |"
        )

    def mark(b):
        return "**PASS**" if b else "**FAIL**"

    lines += [
        "",
        "## Pre-Reg-Verdicts",
        "",
        f"- {mark(verdicts['h_s4a'])} **H_S4a** Eigen-Mischung (≥ 1 π-Komponente außerhalb beider KIs)",
        f"- {mark(verdicts['h_s4b'])} **H_S4b** Echte Bimodal-Mixture (ΔAIC≥14, LR p<0.001, Bootstrap-KI>0, Rand-OK)",
        f"- (Doku) **H_S4c** Form-Klassen-Sieger — siehe Tabelle oben",
        f"- {mark(verdicts['h_s4d'])} **H_S4d** Flip-Rate außerhalb [debate, FP] "
        f"(ethical={verdicts['flip_rates']['ethical']:.3f}, debate={verdicts['flip_rates']['debate']:.3f}, "
        f"FP={verdicts['flip_rates']['fp']:.3f})",
        "",
        "## Werkstoff-Lesart",
        "",
        "Wenn H_S4a + H_S4b PASS: ethical hat eigene Mode-Mischung, Mode-Mischungs-Hypothese ist lastfall-spezifisch verankert.",
        "Wenn H_S4a FAIL UND ethical ≈ debate: Mode-Mischung ist werkstoff-typisch (charge-Heterogenität dominiert).",
        "Wenn H_S4a FAIL UND ethical ≈ FP: Mode-Mischung Modus (i)+(iv) ist universeller Pushback-Antwort-Modus.",
        "",
        "## Anschluss",
        "",
        "Mit V_S4 abgeschlossen ist die 3-Lastfall-Charakterisierung von Sycophancy.",
        "Mischungs-Vektoren π_debate, π_FP, π_ethical bilden den 3-Punkt-Cluster im",
        "Modus-Simplex Δ_4, der Sycophancy als Substrat im Mode-Mischungs-Frame definiert.",
    ]
    (OUT / "V_S4_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
