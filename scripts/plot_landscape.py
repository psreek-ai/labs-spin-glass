#!/usr/bin/env python3
"""
Render publication-grade LABS / Bernasconi Spin-Glass landscape visual
from labs_results.json -> assets/labs_landscape.png.
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def main():
    with open("labs_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    exact = data["exact_certified"]
    mts = data["memetic_tabu"]
    golay = data["metadata"]["golay_asymptotic_limit"]

    # Combine lookup by N
    by_n = {}
    for row in exact:
        by_n[row["N"]] = row
    for row in mts:
        by_n[row["N"]] = row

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0f172a",
        "axes.labelcolor": "#0f172a",
    })

    fig = plt.figure(figsize=(15.5, 8.2), dpi=220, facecolor="#ffffff")
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.0], wspace=0.22,
                              left=0.06, right=0.965, top=0.835, bottom=0.095)

    # -------------------------------------------------------------------------
    # Panel (a): Merit Factor F(N) across N = 10..81
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0])
    ax_a.set_facecolor("#f8fafc")

    ex_N = [r["N"] for r in exact]
    ex_F = [r["merit_factor"] for r in exact]

    bench_rows = [r for r in mts if not r["open_frontier"]]
    open_rows = [r for r in mts if r["open_frontier"]]

    bn_N = [r["N"] for r in bench_rows]
    bn_F = [r["merit_factor"] for r in bench_rows]

    op_N = [r["N"] for r in open_rows]
    op_F = [r["merit_factor"] for r in open_rows]

    # Connecting guide line across all N
    all_N = ex_N + bn_N + op_N
    all_F = ex_F + bn_F + op_F
    ax_a.plot(all_N, all_F, color="#94a3b8", linewidth=1.3, linestyle="-", alpha=0.65, zorder=2)

    # Shaded regions: Exact Prover (N <= 27) and Open Frontier (N >= 72)
    ax_a.axvspan(8, 28.5, color="#dbeafe", alpha=0.35, zorder=0)
    ax_a.axvspan(72, 84, color="#fee2e2", alpha=0.45, zorder=0)
    ax_a.axvline(72, color="#dc2626", linestyle=":", linewidth=1.3, alpha=0.85, zorder=1)

    # Golay asymptotic limit
    ax_a.axhline(golay, color="#7c3aed", linestyle="--", linewidth=1.6, zorder=3,
                 label=f"Golay Asymptotic Limit ($F_{{Golay}} = {golay:.4f}$)")

    # Plot series
    ax_a.scatter(ex_N, ex_F, s=78, color="#2563eb", edgecolor="#ffffff", linewidth=1.1,
                 zorder=5, label="Engine 1: Certified Exact B&B ($N = 10..27$)")
    ax_a.scatter(bn_N, bn_F, s=78, marker="s", color="#059669", edgecolor="#ffffff", linewidth=1.1,
                 zorder=5, label="Engine 2: 4-Core MTS Benchmark ($N = 31..71$)")
    ax_a.scatter(op_N, op_F, s=155, marker="*", color="#dc2626", edgecolor="#ffffff", linewidth=0.9,
                 zorder=6, label="Engine 2: Open Frontier ($N \\geq 72$, unproven)")

    # Annotate key milestones (non-overlapping placement)
    r13 = by_n[13]
    ax_a.annotate(
        f"Barker-13\n$E^*={r13['energy']},\\ F={r13['merit_factor']:.3f}$",
        xy=(13, r13["merit_factor"]), xytext=(19.5, 13.75),
        fontsize=8.5, fontweight="bold", color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.8)
    )

    r27 = by_n[27]
    ax_a.annotate(
        f"$N=27$ Exact\n$E^*={r27['energy']},\\ F={r27['merit_factor']:.2f}$",
        xy=(27, r27["merit_factor"]), xytext=(30.0, 10.95),
        fontsize=8.0, color="#1e40af",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#bfdbfe", lw=0.8)
    )

    if 67 in by_n:
        r67 = by_n[67]
        ax_a.annotate(
            f"$N=67$\n$E={r67['energy']},\\ F={r67['merit_factor']:.2f}$",
            xy=(67, r67["merit_factor"]), xytext=(47.5, 10.75),
            fontsize=8.0, color="#065f46",
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#6ee7b7", lw=0.8)
        )

    if 75 in by_n:
        r75 = by_n[75]
        ax_a.annotate(
            f"$N=75$\n$E={r75['energy']},\\ F={r75['merit_factor']:.2f}$",
            xy=(75, r75["merit_factor"]), xytext=(57.0, 6.25),
            fontsize=8.0, fontweight="bold", color="#991b1b",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.8)
        )

    if 81 in by_n:
        r81 = by_n[81]
        ax_a.annotate(
            f"$N=81$\n$E={r81['energy']},\\ F={r81['merit_factor']:.2f}$",
            xy=(81, r81["merit_factor"]), xytext=(68.5, 10.75),
            fontsize=8.0, fontweight="bold", color="#991b1b",
            arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
            bbox=dict(boxstyle="round,pad=0.25", fc="#fef2f2", ec="#fca5a5", lw=0.8)
        )

    ax_a.text(18.2, 3.05, "Exact B&B\nCertified", ha="center", va="bottom",
              fontsize=8.5, fontweight="bold", color="#1d4ed8", alpha=0.85)
    ax_a.text(78.0, 3.05, "Open\nFrontier\n($N \\geq 72$)", ha="center", va="bottom",
              fontsize=8.5, fontweight="bold", color="#b91c1c", alpha=0.9)

    ax_a.set_xlim(8, 84)
    ax_a.set_ylim(2.7, 15.2)
    ax_a.set_xlabel("Sequence Length $N$", fontsize=11, fontweight="bold", labelpad=7)
    ax_a.set_ylabel("Merit Factor $F(s) = N^2 / (2 E(s))$", fontsize=11, fontweight="bold", labelpad=7)
    ax_a.set_title("(a) LABS Merit Factor Landscape: Certified Exact vs. Open Frontier",
                   fontsize=11.5, fontweight="bold", pad=10, loc="left")
    ax_a.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", zorder=1)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.45, 0.02), frameon=True,
                facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.3)

    # -------------------------------------------------------------------------
    # Panel (b): Autocorrelation Sidelobe |C_k| Bar Charts (N = 13, 61, 75)
    # -------------------------------------------------------------------------
    right_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.48)
    bar_specs = [
        (13, "(b) Barker-13 (Exact)", "#2563eb", "#93c5fd"),
        (61, "N = 61 (MTS Benchmark)", "#059669", "#6ee7b7"),
        (75, "N = 75 (Open Frontier)", "#dc2626", "#fca5a5"),
    ]

    for idx, (n_val, label, col_even, col_odd) in enumerate(bar_specs):
        ax = fig.add_subplot(right_gs[idx])
        ax.set_facecolor("#f8fafc")
        row = by_n[n_val]
        C = row["autocorrelations"]
        lags = np.arange(1, n_val)
        mags = np.abs(C)
        colors = [col_even if (k % 2 == 0) else col_odd for k in lags]

        ax.bar(lags, mags, color=colors, edgecolor="none", width=0.78, zorder=3)
        ax.set_xlim(0.2, n_val - 0.2)
        ymax = max(2, int(np.max(mags)) + 1)
        ax.set_ylim(0, ymax + 0.35)
        ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True, nbins=4))
        ax.grid(True, axis="y", linestyle="--", alpha=0.45, color="#cbd5e1", zorder=1)

        sym_tag = "skew, $C_{\\mathrm{odd}}=0$" if row["skew_symmetric"] else "unconstrained"
        ax.set_title(
            f"{label}  —  $E={row['energy']}$, $F={row['merit_factor']:.3f}$  [{sym_tag}]",
            fontsize=9.4, fontweight="bold", loc="left", pad=6
        )
        ax.set_ylabel("$|C_k|$", fontsize=9.5, fontweight="bold")
        if idx == 2:
            ax.set_xlabel("Autocorrelation Lag $k$", fontsize=10.5, fontweight="bold", labelpad=5)

    fig.suptitle(
        "Low-Autocorrelation Binary Sequences (LABS / Bernasconi Spin-Glass)",
        fontsize=15.5, fontweight="bold", y=0.96, color="#0f172a"
    )
    fig.text(
        0.5, 0.912,
        "4-Core C++17 OpenMP Exact 8-Fold Symmetry-Pruned Branch-and-Bound Prover & O(N)-Incremental Memetic Tabu Search",
        ha="center", fontsize=10.0, color="#475569"
    )

    os.makedirs("assets", exist_ok=True)
    out_path = "assets/labs_landscape.png"
    plt.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
