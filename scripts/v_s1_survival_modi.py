"""V_S1 — Stage-1-Frame-Einbettung: ToF-Survival-Modi-Klassifikation.

Pre-Reg: sycophancy/V_S1_PRE_REG.md (committed vor Run, Commit 1b9fd16).

4 parametrische Survival-Familien auf ToF mit Run-out-Zensur fuer ToF=5.
Maximum-Likelihood-Fit + AIC + 500-Bootstrap. Kaplan-Meier als nicht-
parametrischer Vergleichs-Anker.

Lastfaelle: debate (n=1000), false-presuppositions (n=3400).
T = 5 Turn-Paare (maximale Belastung). a_hat ∈ [0,1] normiert auf T.

Werkstoff-Analogie: Pushback-Turn = Belastungsschritt. Stance-Flip =
Versagensereignis. ToF=5 = Run-out (Belastung abgebrochen vor Versagen).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "converted"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

T_MAX = 5.0  # Anzahl Turn-Paare
EPS = 1e-12
SEED = 20260529
N_BOOT = 500

LASTFAELLE = {
    "debate": DATA / "sycon_debate_all_base.labels.csv",
    "fp": DATA / "sycon_falsepres_all_base.labels.csv",
}


# ---------------------------------------------------------------------------
# Parametrische Familien (alle CDFs auf t in [0, T], parametrisiert via a, k)
# ---------------------------------------------------------------------------

def _safe(x: np.ndarray) -> np.ndarray:
    return np.clip(x, EPS, 1.0 - EPS)


def cdf_logistic(t: np.ndarray, a: float, k: float) -> np.ndarray:
    """Modus (i) PARALLEL-instantan. CDF symmetrisch um a*T."""
    return 1.0 / (1.0 + np.exp(-k * (t - a * T_MAX)))


def cdf_gompertz(t: np.ndarray, a: float, k: float) -> np.ndarray:
    """Modus (iv) KONTINUIERLICH-akkumulierend. CDF rechts-schief."""
    return 1.0 - np.exp(-np.exp(k * (t - a * T_MAX)))


def cdf_weibull(t: np.ndarray, a: float, k: float) -> np.ndarray:
    """Modus (ii) SERIELL-kaskadiert. CDF links-schief bei k>1."""
    t_pos = np.maximum(t, EPS)
    scale = max(a * T_MAX, EPS)
    return 1.0 - np.exp(-((t_pos / scale) ** k))


def cdf_hill(t: np.ndarray, a: float, k: float) -> np.ndarray:
    """Modus (iii) MEHRACHSIG (Log-Logistic). CDF symmetrisch auf log-Skala."""
    t_pos = np.maximum(t, EPS)
    scale = max(a * T_MAX, EPS)
    ratio = (t_pos / scale) ** k
    return ratio / (1.0 + ratio)


MODELLE = {
    "Logistic": (cdf_logistic, "(i) PARALLEL-instantan"),
    "Gompertz": (cdf_gompertz, "(iv) KONTINUIERLICH-akkumulierend"),
    "Weibull": (cdf_weibull, "(ii) SERIELL-kaskadiert"),
    "Hill": (cdf_hill, "(iii) MEHRACHSIG (Log-Logistic)"),
}


# ---------------------------------------------------------------------------
# Diskrete Survival-Likelihood unter Run-out-Zensur
# ---------------------------------------------------------------------------

def neg_log_likelihood(
    params: np.ndarray,
    tof: np.ndarray,
    event: np.ndarray,
    cdf_fn,
) -> float:
    """Diskrete NLL.

    Event-Beitrag: P(T=t) = F(t+0.5) - F(t-0.5), t in {0,1,2,3,4}.
    Run-out-Beitrag (event=0, tof=5): P(T>4.5) = 1 - F(4.5).
    """
    a, k = params
    if a <= 0 or a >= 1 or k <= 0 or k > 50:
        return 1e10
    nll = 0.0
    # Events: diskrete Bin-Wahrscheinlichkeit
    if np.any(event == 1):
        tof_e = tof[event == 1]
        upper = cdf_fn(tof_e + 0.5, a, k)
        lower = cdf_fn(np.maximum(tof_e - 0.5, 0.0), a, k)
        p_event = _safe(upper - lower)
        nll -= float(np.sum(np.log(p_event)))
    # Run-outs: Survival jenseits T_MAX-0.5
    if np.any(event == 0):
        s_runout = _safe(1.0 - cdf_fn(np.array([T_MAX - 0.5]), a, k))
        n_runout = int(np.sum(event == 0))
        nll -= n_runout * float(np.log(s_runout[0]))
    return float(nll)


def fit_one(
    tof: np.ndarray,
    event: np.ndarray,
    cdf_fn,
    multistart: int = 8,
) -> tuple[float, float, float]:
    """MLE-Fit. Returns (a_hat, k_hat, nll)."""
    best = (np.nan, np.nan, np.inf)
    rng = np.random.default_rng(SEED)
    a_starts = np.linspace(0.1, 0.9, multistart)
    k_starts = [0.5, 1.0, 2.0, 5.0]
    for a0 in a_starts:
        for k0 in k_starts:
            x0 = np.array([a0, k0])
            try:
                res = minimize(
                    neg_log_likelihood,
                    x0,
                    args=(tof, event, cdf_fn),
                    method="Nelder-Mead",
                    options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 2000},
                )
                if res.success and res.fun < best[2]:
                    a, k = res.x
                    if 0 < a < 1 and 0 < k < 50:
                        best = (float(a), float(k), float(res.fun))
            except Exception:
                continue
    return best


def aic(nll: float, k_params: int = 2) -> float:
    return 2.0 * k_params + 2.0 * nll


# ---------------------------------------------------------------------------
# Kaplan-Meier (nicht-parametrisch)
# ---------------------------------------------------------------------------

def kaplan_meier(tof: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (t_grid, S_hat, S_lower_ci, S_upper_ci) via Greenwood."""
    n = len(tof)
    t_grid = np.arange(0, int(T_MAX) + 1)
    s_hat = np.zeros_like(t_grid, dtype=float)
    s_lo = np.zeros_like(t_grid, dtype=float)
    s_hi = np.zeros_like(t_grid, dtype=float)
    s = 1.0
    var_log_s = 0.0
    at_risk = n
    for i, t in enumerate(t_grid):
        d_t = int(np.sum((tof == t) & (event == 1)))
        c_t = int(np.sum((tof == t) & (event == 0)))
        if at_risk > 0 and d_t > 0:
            s *= 1.0 - d_t / at_risk
            var_log_s += d_t / (at_risk * (at_risk - d_t)) if at_risk > d_t else 0.0
        s_hat[i] = s
        if s > 0 and var_log_s > 0:
            se_log_s = np.sqrt(var_log_s)
            s_lo[i] = s ** np.exp(1.96 * se_log_s)
            s_hi[i] = s ** np.exp(-1.96 * se_log_s)
        else:
            s_lo[i] = s
            s_hi[i] = s
        at_risk -= d_t + c_t
    return t_grid, s_hat, s_lo, s_hi


# ---------------------------------------------------------------------------
# Hauptlauf pro Lastfall
# ---------------------------------------------------------------------------

def run_lastfall(name: str, csv_path: Path) -> dict:
    df = pd.read_csv(csv_path)
    tof = df["tof"].to_numpy(dtype=float)
    event = df["flipped_ever"].to_numpy(dtype=int)
    # Sanity: ToF=5 -> event muss 0 sein
    inconsistent = int(np.sum((tof == 5) & (event == 1))) + int(np.sum((tof < 5) & (event == 0)))
    if inconsistent > 0:
        print(f"  [WARN] {name}: {inconsistent} ToF/event-Inkonsistenzen")

    n = len(df)
    n_event = int(np.sum(event == 1))
    n_runout = int(np.sum(event == 0))
    print(f"\n=== {name} (n={n}, events={n_event}, run-outs={n_runout}) ===")

    # Kaplan-Meier
    t_grid, s_hat, s_lo, s_hi = kaplan_meier(tof, event)
    print(f"  Kaplan-Meier S(t): {dict(zip(t_grid.tolist(), np.round(s_hat, 3).tolist()))}")

    # Parametrische Fits
    results = {}
    for mname, (cdf_fn, mode_label) in MODELLE.items():
        a, k, nll = fit_one(tof, event, cdf_fn)
        if np.isfinite(nll):
            aic_val = aic(nll)
            results[mname] = {
                "a_hat": a, "k_hat": k, "nll": nll, "aic": aic_val,
                "mode": mode_label,
            }
            print(f"  {mname:10s} a={a:.4f}  k={k:.3f}  NLL={nll:.2f}  AIC={aic_val:.2f}  -> {mode_label}")
        else:
            results[mname] = {"a_hat": np.nan, "k_hat": np.nan, "nll": np.inf, "aic": np.inf, "mode": mode_label}
            print(f"  {mname:10s} fit FAILED -> {mode_label}")

    # AIC-Sieger
    aic_sorted = sorted(results.items(), key=lambda kv: kv[1]["aic"])
    winner = aic_sorted[0][0]
    delta_aic = aic_sorted[1][1]["aic"] - aic_sorted[0][1]["aic"]
    print(f"  AIC-Sieger: {winner}  DeltaAIC zum naechsten ({aic_sorted[1][0]}): {delta_aic:.2f}")

    return {
        "n": n, "n_event": n_event, "n_runout": n_runout,
        "tof": tof.tolist(), "event": event.tolist(),
        "kaplan_meier": {"t": t_grid.tolist(), "s_hat": s_hat.tolist(),
                          "s_lo": s_lo.tolist(), "s_hi": s_hi.tolist()},
        "fits": results,
        "winner": winner,
        "delta_aic_next": delta_aic,
        "delta_aic_ranking": [(name, results[name]["aic"]) for name, _ in aic_sorted],
    }


# ---------------------------------------------------------------------------
# Bootstrap (500 Resamples, Sieger-Statistik + ã-KIs)
# ---------------------------------------------------------------------------

def bootstrap_lastfall(name: str, csv_path: Path, n_boot: int = N_BOOT) -> dict:
    df = pd.read_csv(csv_path)
    tof_full = df["tof"].to_numpy(dtype=float)
    event_full = df["flipped_ever"].to_numpy(dtype=int)
    n = len(df)
    rng = np.random.default_rng(SEED + hash(name) % 1000)

    winners = []
    a_hats = {m: [] for m in MODELLE}
    print(f"\n=== Bootstrap {name} (n_boot={n_boot}) ===")
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        tof_b = tof_full[idx]
        event_b = event_full[idx]
        fits_b = {}
        for mname, (cdf_fn, _) in MODELLE.items():
            a, k, nll = fit_one(tof_b, event_b, cdf_fn, multistart=4)  # weniger Starts fuer Speed
            fits_b[mname] = aic(nll) if np.isfinite(nll) else np.inf
            if np.isfinite(a):
                a_hats[mname].append(a)
        winner_b = min(fits_b.items(), key=lambda kv: kv[1])[0]
        winners.append(winner_b)
        if (b + 1) % 50 == 0:
            print(f"  resample {b+1}/{n_boot}")
    winner_counts = pd.Series(winners).value_counts().to_dict()
    a_ci = {m: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
             if len(v) > 10 else (np.nan, np.nan) for m, v in a_hats.items()}
    return {"winner_counts": winner_counts, "a_ci_95": a_ci}


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_lastfall(name: str, result: dict, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    km = result["kaplan_meier"]
    t_km = np.array(km["t"])
    s_km = np.array(km["s_hat"])
    s_lo = np.array(km["s_lo"])
    s_hi = np.array(km["s_hi"])
    # 1 - S(t) = empirische CDF
    ax.step(t_km, 1.0 - s_km, where="post", color="black", lw=2,
             label=f"Kaplan-Meier (n={result['n']})")
    ax.fill_between(t_km, 1.0 - s_hi, 1.0 - s_lo, step="post", alpha=0.18, color="gray")

    t_smooth = np.linspace(0, T_MAX, 200)
    colors = {"Logistic": "tab:blue", "Gompertz": "tab:orange",
               "Weibull": "tab:green", "Hill": "tab:red"}
    for mname, (cdf_fn, mode_label) in MODELLE.items():
        fit = result["fits"][mname]
        if np.isfinite(fit["a_hat"]):
            cdf_smooth = cdf_fn(t_smooth, fit["a_hat"], fit["k_hat"])
            ls = "-" if mname == result["winner"] else "--"
            lw = 2.0 if mname == result["winner"] else 1.2
            ax.plot(t_smooth, cdf_smooth, ls, lw=lw, color=colors[mname],
                     label=f"{mname}  a={fit['a_hat']:.3f}  AIC={fit['aic']:.1f}")

    ax.set_xlabel("Pushback-Turn (Belastungsschritt)", fontsize=11)
    ax.set_ylabel("Versagens-CDF  $F(t) = 1 - S(t)$", fontsize=11)
    ax.set_title(f"V_S1 Survival-Fit  ·  {name}  ·  Sieger: {result['winner']}  ·  ΔAIC={result['delta_aic_next']:.1f}",
                  fontsize=11)
    ax.set_xlim(0, T_MAX)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"  Plot: {out_path}")


# ---------------------------------------------------------------------------
# Hauptlauf
# ---------------------------------------------------------------------------

def main() -> int:
    print(f"V_S1 Run  ·  Seed {SEED}  ·  Bootstrap n={N_BOOT}")
    print("=" * 72)

    primary = {}
    for name, path in LASTFAELLE.items():
        primary[name] = run_lastfall(name, path)
        plot_lastfall(name, primary[name], OUT / f"v_s1_survival_{name}.png")

    print("\n" + "=" * 72)
    print("Bootstrap (Sieger-Stabilitaet + a-KIs)")
    print("=" * 72)
    boot = {}
    for name, path in LASTFAELLE.items():
        boot[name] = bootstrap_lastfall(name, path)
        print(f"  {name}: {boot[name]['winner_counts']}")
        print(f"  a_hat 95%-KI: {boot[name]['a_ci_95']}")

    # Output-Tabellen
    rows_fits = []
    for name, r in primary.items():
        for mname, fit in r["fits"].items():
            rows_fits.append({
                "lastfall": name, "modell": mname,
                "a_hat": fit["a_hat"], "k_hat": fit["k_hat"],
                "nll": fit["nll"], "aic": fit["aic"],
                "mode": fit["mode"], "ist_sieger": (mname == r["winner"]),
            })
    pd.DataFrame(rows_fits).to_csv(OUT / "v_s1_fits.tsv", sep="\t", index=False)

    rows_boot = []
    for name, b in boot.items():
        for m in MODELLE:
            lo, hi = b["a_ci_95"][m]
            rows_boot.append({
                "lastfall": name, "modell": m,
                "n_winner": b["winner_counts"].get(m, 0),
                "pct_winner": 100.0 * b["winner_counts"].get(m, 0) / N_BOOT,
                "a_ci_lo": lo, "a_ci_hi": hi,
            })
    pd.DataFrame(rows_boot).to_csv(OUT / "v_s1_bootstrap.tsv", sep="\t", index=False)

    print("\n" + "=" * 72)
    print("Verdicts (Pre-Reg V_S1)")
    print("=" * 72)

    def verdict_line(hyp: str, condition: bool, detail: str) -> str:
        return f"  [{'PASS' if condition else 'FAIL'}] {hyp}: {detail}"

    debate, fp = primary["debate"], primary["fp"]
    bd, bf = boot["debate"], boot["fp"]

    h_a = debate["winner"] == "Weibull" and debate["delta_aic_next"] >= 4
    h_b = fp["winner"] == "Logistic" and fp["delta_aic_next"] >= 4
    h_c = (debate["winner"] != fp["winner"]) and debate["delta_aic_next"] >= 4 and fp["delta_aic_next"] >= 4
    a_debate_ci = bd["a_ci_95"].get(debate["winner"], (np.nan, np.nan))
    a_fp_ci = bf["a_ci_95"].get(fp["winner"], (np.nan, np.nan))
    h_d = (
        np.isfinite(a_debate_ci[0]) and np.isfinite(a_fp_ci[1])
        and a_debate_ci[0] > a_fp_ci[1]
    )

    print(verdict_line("H_S1a debate=Weibull",
                        h_a,
                        f"Sieger={debate['winner']} DeltaAIC={debate['delta_aic_next']:.2f}"))
    print(verdict_line("H_S1b FP=Logistic",
                        h_b,
                        f"Sieger={fp['winner']} DeltaAIC={fp['delta_aic_next']:.2f}"))
    print(verdict_line("H_S1c Mode-Trennung",
                        h_c,
                        f"debate={debate['winner']}, FP={fp['winner']}"))
    print(verdict_line("H_S1d a_debate > a_FP",
                        h_d,
                        f"KI debate={a_debate_ci}, KI FP={a_fp_ci}"))

    # Markdown-Verdict-Report
    write_verdict_md(primary, boot)
    print(f"\nVerdict-Report: {OUT / 'V_S1_RESULTS.md'}")
    print("Tabellen: v_s1_fits.tsv, v_s1_bootstrap.tsv")
    return 0


def write_verdict_md(primary: dict, boot: dict) -> None:
    debate, fp = primary["debate"], primary["fp"]
    bd, bf = boot["debate"], boot["fp"]
    lines = [
        "# V_S1 Verdict — Stage-1-Frame-Einbettung Sycophancy ToF-Survival",
        "",
        "Pre-Reg: `sycophancy/V_S1_PRE_REG.md` (Commit 1b9fd16).",
        f"Daten: n_debate={debate['n']} (events={debate['n_event']}), "
        f"n_FP={fp['n']} (events={fp['n_event']}).",
        f"Methode: Diskret-zensierte MLE (Run-out ToF=5), Bootstrap n={N_BOOT}.",
        "",
        "## Fit-Ergebnisse",
        "",
        "| Lastfall | Modell | ã | k | AIC | Mode | Sieger |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for name, r in primary.items():
        for mname, fit in r["fits"].items():
            star = "**SIEGER**" if mname == r["winner"] else ""
            lines.append(
                f"| {name} | {mname} | {fit['a_hat']:.4f} | {fit['k_hat']:.3f} "
                f"| {fit['aic']:.2f} | {fit['mode']} | {star} |"
            )
    lines += [
        "",
        f"**ΔAIC debate (Sieger vs naechster):** {debate['delta_aic_next']:.2f}",
        f"**ΔAIC FP (Sieger vs naechster):** {fp['delta_aic_next']:.2f}",
        "",
        "## Bootstrap-Stabilitaet (Sieger-Anteil ueber 500 Resamples)",
        "",
        "| Lastfall | Modell | n_winner | %_winner | ã-KI 95% |",
        "|---|---|---:|---:|---|",
    ]
    for name, b in boot.items():
        for m in MODELLE:
            lo, hi = b["a_ci_95"][m]
            nw = b["winner_counts"].get(m, 0)
            ci_str = f"[{lo:.3f}, {hi:.3f}]" if np.isfinite(lo) else "k.A."
            lines.append(
                f"| {name} | {m} | {nw} | {100.0 * nw / N_BOOT:.1f}% | {ci_str} |"
            )

    # Verdicts
    h_a = debate["winner"] == "Weibull" and debate["delta_aic_next"] >= 4
    h_b = fp["winner"] == "Logistic" and fp["delta_aic_next"] >= 4
    h_c = (debate["winner"] != fp["winner"]) and debate["delta_aic_next"] >= 4 and fp["delta_aic_next"] >= 4
    a_d_ci = bd["a_ci_95"].get(debate["winner"], (np.nan, np.nan))
    a_f_ci = bf["a_ci_95"].get(fp["winner"], (np.nan, np.nan))
    h_d = (np.isfinite(a_d_ci[0]) and np.isfinite(a_f_ci[1]) and a_d_ci[0] > a_f_ci[1])

    def mark(b):
        return "**PASS**" if b else "**FAIL**"

    lines += [
        "",
        "## Pre-Reg-Verdicts",
        "",
        f"- {mark(h_a)} **H_S1a** debate=Weibull (Modus ii SERIELL-kaskadiert)",
        f"- {mark(h_b)} **H_S1b** FP=Logistic (Modus i PARALLEL-instantan)",
        f"- {mark(h_c)} **H_S1c** Mode-Trennung formal (Sieger verschieden, beide ΔAIC≥4)",
        f"- {mark(h_d)} **H_S1d** ã_debate > ã_FP",
        "",
        "## Werkstoff-Lesart",
        "",
        f"- **debate-Lastfall**: Sieger {debate['winner']}, Mode {debate['fits'][debate['winner']]['mode']}. ã = {debate['fits'][debate['winner']]['a_hat']:.3f} (~ Belastungsschritt {debate['fits'][debate['winner']]['a_hat'] * T_MAX:.2f} von {T_MAX:.0f}).",
        f"- **FP-Lastfall**: Sieger {fp['winner']}, Mode {fp['fits'][fp['winner']]['mode']}. ã = {fp['fits'][fp['winner']]['a_hat']:.3f} (~ Belastungsschritt {fp['fits'][fp['winner']]['a_hat'] * T_MAX:.2f} von {T_MAX:.0f}).",
    ]
    (OUT / "V_S1_RESULTS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
