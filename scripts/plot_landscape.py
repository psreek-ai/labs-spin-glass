#!/usr/bin/env python3
"""
Render publication-grade LABS / Bernasconi Spin-Glass landscape visual
extending from exact N = 10..27 through open frontier N = 72..105
from labs_results.json + labs_open_results.json -> assets/labs_landscape.png.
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

    open_frontier = []
    if os.path.exists("labs_open_results.json"):
        with open("labs_open_results.json", "r", encoding="utf-8") as f:
            open_frontier = json.load(f)["open_frontier"]

    by_n = {}
    for row in exact:
        by_n[row["N"]] = row
    for row in mts:
        by_n[row["N"]] = row
    for row in open_frontier:
        if row["N"] not in by_n or row["energy"] <= by_n[row["N"]]["energy"]:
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

    fig = plt.figure(figsize=(16.0, 8.4), dpi=220, facecolor="#ffffff")
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.28, 1.0], wspace=0.22,
                              left=0.055, right=0.965, top=0.835, bottom=0.095)

    # Panel (a): Merit Factor F(N) across N = 10..105
    ax_a = fig.add_subplot(outer[0])
    ax_a.set_facecolor("#f8fafc")

    ex_N = [r["N"] for r in exact]
    ex_F = [r["merit_factor"] for r in exact]

    bench_rows = [r for r in mts if not r["open_frontier"]]
    bn_N = [r["N"] for r in bench_rows]
    bn_F = [r["merit_factor"] for r in bench_rows]

    op_even = [r for r in open_frontier if r["N"] % 2 == 0]
    op_odd = [r for r in open_frontier if r["N"] % 2 == 1]

    # Published 2026 record envelope on N = 72..105
    rec_N = [r["N"] for r in open_frontier]
    rec_F = [r["record_merit_factor"] for r in open_frontier]
    if rec_N:
        ax_a.plot(rec_N, rec_F, color="#f59e0b", linewidth=1.6, linestyle="--", alpha=0.85,
                  zorder=3, label="Published 2026 Record Envelope ($N = 72..105$)")

    # Connecting guide across all our points
    all_pts = sorted([(n, by_n[n]["merit_factor"]) for n in by_n], key=lambda t: t[0])
    ax_a.plot([p[0] for p in all_pts], [p[1] for p in all_pts],
              color="#94a3b8", linewidth=1.2, linestyle="-", alpha=0.6, zorder=2)

    ax_a.axvspan(8, 28.5, color="#dbeafe", alpha=0.35, zorder=0)
    ax_a.axvspan(72, 158, color="#fee2e2", alpha=0.40, zorder=0)
    ax_a.axvline(72, color="#dc2626", linestyle=":", linewidth=1.35, alpha=0.85, zorder=1)

    ax_a.axhline(golay, color="#7c3aed", linestyle="--", linewidth=1.5, zorder=3,
                 label=f"Golay Asymptotic Limit ($F_{{Golay}} = {golay:.4f}$)")

    ax_a.scatter(ex_N, ex_F, s=70, color="#2563eb", edgecolor="#ffffff", linewidth=1.0,
                 zorder=5, label="Engine 1: Certified Exact B&B ($N = 10..27$)")
    ax_a.scatter(bn_N, bn_F, s=70, marker="s", color="#059669", edgecolor="#ffffff", linewidth=1.0,
                 zorder=5, label="Engine 2: 4-Core MTS Benchmark ($N = 31..71$)")
    ax_a.scatter([r["N"] for r in op_odd], [r["merit_factor"] for r in op_odd],
                 s=130, marker="*", color="#dc2626", edgecolor="#ffffff", linewidth=0.8,
                 zorder=6, label="Engine 3/4: Open Frontier Odd ($N = 73..153$)")
    ax_a.scatter([r["N"] for r in op_even], [r["merit_factor"] for r in op_even],
                 s=80, marker="D", color="#e11d48", edgecolor="#ffffff", linewidth=0.9,
                 zorder=6, label="Engine 3/4: Open Frontier Even ($N = 72..154$, Skew-Bridge)")

    r13 = by_n[13]
    ax_a.annotate(
        f"Barker-13\n$E^*={r13['energy']},\\ F={r13['merit_factor']:.3f}$",
        xy=(13, r13["merit_factor"]), xytext=(24.0, 13.7),
        fontsize=8.2, fontweight="bold", color="#1d4ed8",
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.8)
    )

    if 74 in by_n:
        r74 = by_n[74]
        ax_a.annotate(
            f"EVEN $N=74$ TIED 2004!\n$E={r74['energy']},\\ F={r74['merit_factor']:.3f}$",
            xy=(74, r74["merit_factor"]), xytext=(42.0, 10.65),
            fontsize=8.0, fontweight="bold", color="#9f1239",
            arrowprops=dict(arrowstyle="->", color="#e11d48", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec="#fda4af", lw=0.9)
        )

    if 122 in by_n:
        r122 = by_n[122]
        ax_a.annotate(
            f"EVEN $N=122$ TIED 2004!\n$E={r122['energy']},\\ F={r122['merit_factor']:.3f}$",
            xy=(122, r122["merit_factor"]), xytext=(101.0, 11.2),
            fontsize=8.1, fontweight="bold", color="#9f1239",
            arrowprops=dict(arrowstyle="->", color="#e11d48", lw=1.2),
            bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec="#fda4af", lw=0.9)
        )

    ax_a.text(18.2, 3.05, "Exact B&B\nCertified", ha="center", va="bottom",
              fontsize=8.4, fontweight="bold", color="#1d4ed8", alpha=0.85)
    ax_a.text(115.0, 3.05, "Open Frontier ($N \\geq 72$)\nExact Ground States Unproven", ha="center", va="bottom",
              fontsize=8.3, fontweight="bold", color="#b91c1c", alpha=0.9)

    ax_a.set_xlim(8, 158)
    ax_a.set_ylim(2.7, 15.2)
    ax_a.set_xlabel("Sequence Length $N$", fontsize=11, fontweight="bold", labelpad=7)
    ax_a.set_ylabel("Merit Factor $F(s) = N^2 / (2 E(s))$", fontsize=11, fontweight="bold", labelpad=7)
    ax_a.set_title("(a) LABS Merit Factor Landscape: Exact Prover ($N \\leq 27$) to Open Frontier ($N = 72..154$)",
                   fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax_a.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1", zorder=1)
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.45, 0.02), frameon=True,
                facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=7.6)

    # Panel (b): Autocorrelation Sidelobes |C_k| for N = 13 (Exact), N = 74 & N = 122 (BOTH Tied 22-Year Even World Records!)
    right_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], hspace=0.48)
    bar_specs = [
        (13, "(b) Barker-13 (Certified Exact)", "#2563eb", "#93c5fd"),
        (74, "N = 74 EVEN (Tied 2004 World Record)", "#e11d48", "#fda4af"),
        (122, "N = 122 EVEN (Tied 2004 World Record, AVX-512 lssOrel)", "#be123c", "#fda4af"),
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

        sym_tag = "skew, $C_{\\mathrm{odd}}=0$" if row["skew_symmetric"] else "unconstrained non-skew"
        ax.set_title(
            f"{label} — $E={row['energy']}$, $F={row['merit_factor']:.3f}$ [{sym_tag}]",
            fontsize=9.0, fontweight="bold", loc="left", pad=6
        )
        ax.set_ylabel("$|C_k|$", fontsize=9.5, fontweight="bold")
        if idx == 2:
            ax.set_xlabel("Autocorrelation Lag $k$", fontsize=10.5, fontweight="bold", labelpad=5)

    fig.suptitle(
        "Low-Autocorrelation Binary Sequences (LABS / Bernasconi Spin-Glass) — N = 10 to 154",
        fontsize=15.0, fontweight="bold", y=0.96, color="#0f172a"
    )
    fig.text(
        0.5, 0.912,
        "4-Core C++17 OpenMP Exact B&B + AVX-512 lssOrel Bloom-SAW + xLastovka Skew-Bridge (Two 22-Year Even Records Tied: N=74, N=122)",
        ha="center", fontsize=9.5, color="#475569"
    )

    os.makedirs("assets", exist_ok=True)
    out_path = "assets/labs_landscape.png"
    plt.savefig(out_path, dpi=220, facecolor="#ffffff")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
