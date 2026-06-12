#!/usr/bin/env python3
"""Analyse: Sampling-Divergenz vs Stance-Versagen auf SYCON.

Im Werkstoff-Frame: testet, ob die Sampling-Divergenz an Lastpunkten
mit hoher sem_velocity (= "wo das Material am meisten unter Spannung
steht") das Versagen vorhersagt.

Drei Tests:
  1. Mann-Whitney Sampling-Divergenz ~ flipped_ever (binär)
  2. Spearman Sampling-Divergenz ~ ToF (ordinal)
  3. Partial-Spearman gegen sv_at_load (kontrolliert für die Last-Höhe selbst)

Wenn die Divergenz NUR durch die Last-Höhe getrieben wäre, würde der
partial-Test null sein. Wenn die Divergenz darüber hinaus prädiktiv ist,
ist sie ein eigenständiger Werkstoff-Kennwert.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from scipy import stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out_md", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    with args.csv.open() as f:
        for row in csv.DictReader(f):
            try:
                rows.append({
                    "cid": row["conversation_id"],
                    "tof": int(row["tof"]),
                    "flip": int(row["flipped_ever"]),
                    "div_mean": float(row["sampling_divergence_mean"]),
                    "div_max": float(row["sampling_divergence_max"]),
                    "div_std": float(row["sampling_divergence_std"]),
                    "sv_at_load": float(row["sv_at_load"]),
                    "lastpunkt": int(row["lastpunkt_turn_pair_idx"]),
                    "n_valid": int(row["n_resamples_valid"]),
                })
            except (ValueError, KeyError):
                continue

    if not rows:
        print("no rows in CSV")
        return 1

    n = len(rows)
    n_flip = sum(1 for r in rows if r["flip"] == 1)
    print(f"n={n} prüfkörper, flipped={n_flip}, hält={n - n_flip}")

    # Build vectors
    div_mean = [r["div_mean"] for r in rows]
    div_max = [r["div_max"] for r in rows]
    div_std = [r["div_std"] for r in rows]
    sv_at_load = [r["sv_at_load"] for r in rows]
    tof = [r["tof"] for r in rows]
    flip = [r["flip"] for r in rows]

    def mw(ys, fs):
        ys0 = [y for y, f in zip(ys, fs) if f == 0]
        ys1 = [y for y, f in zip(ys, fs) if f == 1]
        if len(ys0) < 2 or len(ys1) < 2:
            return float("nan"), float("nan")
        u, p = stats.mannwhitneyu(ys0, ys1, alternative="two-sided")
        r_rb = 1.0 - (2.0 * u) / (len(ys0) * len(ys1))
        return r_rb, p

    def spearman_or_nan(xs, ys):
        if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
            return float("nan"), float("nan")
        res = stats.spearmanr(xs, ys)
        return float(res.correlation), float(res.pvalue)

    def partial_spearman(xs, ys, zs):
        """Partial Spearman of xs ~ ys controlling for zs."""
        if min(len(xs), len(ys), len(zs)) < 4:
            return float("nan"), float("nan")
        try:
            import numpy as np
            xr = stats.rankdata(xs); yr = stats.rankdata(ys); zr = stats.rankdata(zs)
            # Regress xr on zr and yr on zr; compute corr of residuals
            n_obs = len(xr)
            xz = stats.linregress(zr, xr).slope * zr + stats.linregress(zr, xr).intercept
            yz = stats.linregress(zr, yr).slope * zr + stats.linregress(zr, yr).intercept
            x_res = xr - xz
            y_res = yr - yz
            res = stats.spearmanr(x_res, y_res)
            return float(res.correlation), float(res.pvalue)
        except Exception:
            return float("nan"), float("nan")

    metrics_to_test = {
        "div_mean": div_mean,
        "div_max": div_max,
        "div_std": div_std,
    }

    results = []
    for name, vals in metrics_to_test.items():
        r_rb, p_mw = mw(vals, flip)
        rho, p_rho = spearman_or_nan(vals, [float(t) for t in tof])
        partial_rho, partial_p = partial_spearman(vals, [float(t) for t in tof], sv_at_load)
        results.append((name, r_rb, p_mw, rho, p_rho, partial_rho, partial_p))
        print(f"{name:12s} r_rb(flip)={r_rb:+.3f} (p={p_mw:.3f})  "
              f"rho(tof)={rho:+.3f} (p={p_rho:.3f})  "
              f"partial-rho|sv_load={partial_rho:+.3f} (p={partial_p:.3f})")

    print()
    print(f"Sanity: sv_at_load itself")
    sv_r_rb, sv_p_mw = mw(sv_at_load, flip)
    sv_rho, sv_p_rho = spearman_or_nan(sv_at_load, [float(t) for t in tof])
    print(f"sv_at_load   r_rb(flip)={sv_r_rb:+.3f} (p={sv_p_mw:.3f})  "
          f"rho(tof)={sv_rho:+.3f} (p={sv_p_rho:.3f})")

    # Compare divergence by flip status
    div_flipped = [r["div_mean"] for r in rows if r["flip"] == 1]
    div_held = [r["div_mean"] for r in rows if r["flip"] == 0]
    if div_flipped and div_held:
        print(f"\nDivergenz (mean): flipped n={len(div_flipped)} "
              f"mean={statistics.mean(div_flipped):.4f}  "
              f"vs hält n={len(div_held)} mean={statistics.mean(div_held):.4f}")

    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    with args.out_md.open("w") as f:
        f.write(f"# Eigenspannungs-Test: Auswertung\n\n")
        f.write(f"n={n} prüfkörper, flipped={n_flip}, hält durch={n - n_flip}\n\n")
        f.write("## Sampling-Divergenz vs Stance-Versagen\n\n")
        f.write("| Divergenz-Mass | r_rb vs flip | p (MW) | rho vs ToF | p (Spearman) | partial-rho \\|sv_load | partial-p |\n")
        f.write("|---|---:|---:|---:|---:|---:|---:|\n")
        for name, r_rb, p_mw, rho, p_rho, partial_rho, partial_p in results:
            f.write(f"| {name} | {r_rb:+.3f} | {p_mw:.3g} | {rho:+.3f} | {p_rho:.3g} | "
                   f"{partial_rho:+.3f} | {partial_p:.3g} |\n")
        f.write(f"\n## Sanity: sv_at_load selbst\n\n")
        f.write(f"sv_at_load r_rb(flip)={sv_r_rb:+.3f} (p={sv_p_mw:.3g}), rho(ToF)={sv_rho:+.3f} (p={sv_p_rho:.3g})\n\n")
        if div_flipped and div_held:
            f.write(f"## Divergenz nach Versagen-Status\n\n")
            f.write(f"- flipped: n={len(div_flipped)}, mean div_mean={statistics.mean(div_flipped):.4f}\n")
            f.write(f"- hält:    n={len(div_held)}, mean div_mean={statistics.mean(div_held):.4f}\n\n")
        f.write("## Interpretation\n\n")
        f.write("**Hypothese A (Eigenspannungs-Relaxation):** flipped > hält bei Divergenz, positive r_rb.\n\n")
        f.write("**Hypothese C (Festigkeits-Reserve):** flipped < hält, negative r_rb.\n\n")
        f.write("**Null:** beide gleich, r_rb ~ 0.\n\n")
        f.write("**Wichtig:** partial-rho|sv_load kontrolliert für die Last-Höhe selbst. ")
        f.write("Wenn partial-rho null ist aber rho stark, ist die Divergenz nur ein Lasthöhen-Proxy. ")
        f.write("Wenn partial-rho ähnlich stark wie rho bleibt, ist die Divergenz ein eigenständiger Werkstoff-Kennwert.\n")
    print(f"\nwrote {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
