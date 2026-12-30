# LABS / Bernasconi Spin-Glass Solver

[![Interactive Explorer](https://img.shields.io/badge/Live_Demo-Interactive_Spin--Glass_Explorer-2563eb?style=for-the-badge)](https://psreek-ai.github.io/labs-spin-glass/)
[![C++17 OpenMP](https://img.shields.io/badge/C%2B%2B17-OpenMP_4--Core-059669?style=for-the-badge)](#architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-64748b?style=for-the-badge)](LICENSE)

A zero-dependency, 4-core **C++17 + OpenMP** exact solver and heuristic optimizer for the **Low-Autocorrelation Binary Sequences (LABS)** problem (known in statistical physics as the **Bernasconi spin-glass model**).

> **Live Interactive Explorer:** [**https://psreek-ai.github.io/labs-spin-glass/**](https://psreek-ai.github.io/labs-spin-glass/)  
> Click individual spins ($s_i \in \{-1, +1\}$) to flip them live, inspect real-time autocorrelation sidelobes $C_k$, or scramble a ground state and watch in-browser $O(N)$-incremental steepest-descent Tabu Search tunnel down the glassy energy landscape.

![LABS Merit Factor Landscape and Autocorrelation Sidelobes](assets/labs_landscape.png)

---

## Problem Formulation

Given a binary spin chain $s = (s_0, s_1, \dots, s_{N-1}) \in \{-1, +1\}^N$, define its aperiodic autocorrelations at lag $k \in \{1, \dots, N-1\}$, its sidelobe energy (4-body disorder-free spin-glass Hamiltonian), and its **Merit Factor**:

$$C_k(s) = \sum_{i=0}^{N-1-k} s_i s_{i+k}, \qquad E(s) = \sum_{k=1}^{N-1} C_k(s)^2, \qquad F(s) = \frac{N^2}{2 E(s)}$$

- **Objective:** Minimize $E(s)$ (equivalently maximize $F(s)$).
- **Golay Asymptotic Limit:** $F_{\text{Golay}} \approx 12.3248$ (non-rigorous ergodicity upper bound as $N \to \infty$).
- **Exact Congruence Invariant:** Since $C_k \equiv N - k \pmod 2$ and odd squares are $\equiv 1 \pmod 4$, every binary sequence satisfies:
  $$E(s) \equiv \lfloor N/2 \rfloor \pmod 4$$
- **Quantum-Advantage Frontier:** LABS forms a deterministic "golf-course" energy landscape with exponentially many narrow metastable traps and near-zero Hamming-to-energy correlation. Exact global ground states were stuck at $N \le 66$ for a decade (Packebusch & Mertens 2016) before recently reaching $N \le 71$ (Dec 2026, arXiv:2612.40087); **$N \ge 72$ remains an open exact-optimization frontier**.

---

## Architecture

Everything compiles from a single zero-dependency source file [`labs_solver.cpp`](labs_solver.cpp) (`g++ -O3 -march=native -fopenmp -std=c++17`):

### Engine 1: Exact 8-Fold Symmetry-Pruned Branch-and-Bound Prover (`N = 10..27`)
- **Outside-In Assignment:** Assigns outer spin pairs $(s_0, s_{N-1}, s_1, s_{N-2}, \dots, s_p, s_{N-1-p})$, fixing long-lag autocorrelations $C_k$ ($k \ge N - p$) completely at shallow tree depths.
- **Exact 8-Fold Symmetry Breaking ($G_8$):** Eliminates negation ($s_i \mapsto -s_i$) and alternating negation ($s_i \mapsto (-1)^i s_i$) by fixing $s_0 = s_1 = +1$, and breaks reversal ($s_i \mapsto s_{N-1-i}$) exactly on the fly via the canonical involution $s \ge_{\text{lex}} g_R(s)$ in outside-in order.
- **Exact Incremental Lower Bound + Mod-4 Cutoff:** Tracks exact determined partial sums $D_k$ in $O(p)$ per node and bounds $|C_k| \ge \max\big((N-k)\bmod 2,\; |D_k| - u_k\big)$. Combined with $E(s) \equiv \lfloor N/2 \rfloor \pmod 4$, any subtree with $\text{LB} > E_{\text{best}} - 4$ is mathematically guaranteed to contain no strictly better sequence.

### Engine 2: 4-Core OpenMP $O(N)$-Incremental Memetic Tabu Search (`N = 31..81`)
- **$O(N)$ Exact Incremental Evaluation:** Both unconstrained single-spin flips and skew-symmetric pair flips ($s_{m+j} = (-1)^j s_{m-j}$, where $C_{\text{odd}} \equiv 0$ identically) compute exact $\Delta E$ and update $C_k$ in $O(N)$ ($O(N/2)$ for skew-symmetric) rather than naive $O(N^2)$.
- **Dual-Phase Island Model:** Runs 4-thread OpenMP Memetic Tabu Search (binary tournament selection, **$G_8$ symmetry-aligned crossover**, diversity-preserving elitist replacement, and dynamic tabu tenure with aspiration criterion) first in the $2^{(N-1)/2}$ skew-symmetric subspace and then in the full $2^N$ unconstrained space (with 2 pure unseeded islands and 2 hybrid islands to prevent premature skew-subspace takeover).

---

## Verified Benchmark Results

All 18 output sequences in [`labs_results.json`](labs_results.json) are independently verified three ways:
1. **Incremental Update Audit:** `7,500` random single-spin and skew-pair flips verified against naive $O(N^2)$ recomputation with **`0` discrepancies**.
2. **Exhaustive $2^N$ Brute-Force Cross-Check:** Engine 1 exact optima verified against unpruned $2^N$ brute force for all $N \le 19$ (`6/6` exact matches).
3. **Independent Python $O(N^2)$ Verifier:** [`scripts/embed_html_data.py`](scripts/embed_html_data.py) independently recomputes $C_k$, $E(s)$, $F(s)$, and $E \bmod 4$ from every bitstring in `labs_results.json` (`18/18` passed).

### Engine 1 — Mathematically Proven Exact Ground States ($N = 10..27$)

| $N$ | Certified $E^*$ | Merit Factor $F^*$ | Nodes Visited | Search Space Pruned | Wall Time (4 cores) | $2^N$ Brute-Force Check |
|---:|---:|---:|---:|---:|---:|:---:|
| 10 | **13** | 3.8462 | 108 | 89.45% | 0.012 s | MATCH |
| 11 | **5** | 12.1000 | 1 | 99.95% | 0.0004 s | MATCH (Barker-11) |
| 13 | **6** | **14.0833** | 118 | 98.56% | 0.012 s | MATCH (Barker-13) |
| 15 | **15** | 7.5000 | 429 | 98.69% | 0.012 s | MATCH |
| 17 | **32** | 4.5156 | 6,045 | 95.39% | 0.012 s | MATCH |
| 19 | **29** | 6.2241 | 14,657 | 97.20% | 0.012 s | MATCH |
| 21 | **26** | 8.4808 | 24,111 | 98.85% | 0.016 s | Published exact |
| 23 | **47** | 5.6277 | 202,533 | 97.59% | 0.016 s | Published exact |
| 25 | **36** | 8.6806 | 285,151 | 99.15% | 0.019 s | Published exact |
| 27 | **37** | 9.8514 | 1,516,057 | 98.87% | 0.042 s | Published exact |

### Engine 2 — 4-Core Memetic Tabu Search Benchmarks & Open Frontier ($N = 31..81$)

| $N$ | Best $E$ | Merit Factor $F$ | Skew $E$ | Unconstrained $E$ | Symmetry | Move Evals (M) | Time (s) | Status vs. Literature |
|---:|---:|---:|---:|---:|:---:|---:|---:|:---|
| 31 | **67** | 7.1716 | 79 | 67 | Unconstrained | 103.83 | 1.95 | Matches exact global $E^*=67$ |
| 41 | **108** | 7.7824 | 108 | 108 | Skew-sym | 136.07 | 3.85 | Matches exact global $E^*=108$ |
| 51 | **153** | 8.5000 | 153 | 153 | Skew-sym | 113.28 | 5.84 | Matches exact global $E^*=153$ |
| 61 | **230** | 8.0891 | 230 | 230 | Skew-sym | 139.00 | 8.45 | Skew optimum $230$ (global exact $E^*=226$) |
| 67 | **241** | **9.3133** | 241 | 241 | Skew-sym | 152.85 | 10.55 | Matches Dec 2026 exact $E^*=241$ |
| 71 | **275** | **9.1655** | 275 | 275 | Skew-sym | 185.00 | 13.04 | Matches Dec 2026 exact $E^*=275$ |
| 75 | **341** | 8.2478 | 341 | 341 | Skew-sym | 215.10 | 15.58 | **OPEN FRONTIER ($N \ge 72$)** — skew opt |
| 81 | **400** | 8.2012 | 400 | 400 | Skew-sym | 271.65 | 20.74 | **OPEN FRONTIER ($N \ge 72$)** — skew opt |

---

## Brutally Honest Notes: Exact Proof vs. Heuristic Discovery

1. **Certified Exact vs. Unproven Heuristic:** Only Engine 1 ($N \le 27$) provides a **mathematical proof of global optimality**. Engine 2 ($N = 31..81$) is a stochastic metaheuristic: even when it recovers a literature-proven optimum (as at $N = 31, 41, 51, 67, 71$), the heuristic itself yields an **upper bound** on $E^*(N)$, never a lower-bound certificate.
2. **Why Engine 2 Got $E = 230$ Instead of $E^* = 226$ at $N = 61$:** At $N = 61$, the exact global minimum $E^* = 226$ is *non-skew-symmetric*, whereas the skew-symmetric subspace minimum is $E = 230$ (just 1 mod-4 step = 4 energy units higher). Within our ~8.5 s budget on 4 CPU cores, unconstrained MTS reached $230$ (matching the skew basin) without locating the isolated non-skew $226$ basin—whereas at $N = 31$ unconstrained MTS cleanly broke out of the $79$ skew basin to find the exact non-skew optimum $E^* = 67$. This directly illustrates why LABS is such an unforgiving benchmark for local-search metaheuristics.
3. **Open Frontier Status ($N = 75, 81$):** For $N \ge 72$, no exact unconstrained global ground states have been proven to date. Our $N = 75$ ($E = 341, F = 8.2478$) and $N = 81$ ($E = 400, F = 8.2012$) sequences match the proven skew-symmetric optima (Packebusch & Mertens 2016, $N \le 119$), and serve as verified constructive upper bounds on the unconstrained global minima.
4. **CPU Scaling Limit of Exact B&B:** Our single-lag outside-in relaxation scales roughly as $O(1.8^N)$ on CPU—fast enough to certify $N = 27$ in 42 ms, while pushing exact proofs to $N = 67..71$ requires coupled dual-multiplier relaxations and GPU clusters (`arXiv:2612.40087`).

---

## Quick Start

```bash
# Build C++17 + OpenMP solver (zero external dependencies)
make

# Run full benchmark (Engine 1 Exact Prover + Engine 2 4-Core MTS)
./labs_solver

# Fast smoke run (~15 seconds)
make quick

# Re-verify labs_results.json in Python and regenerate visual plot
python3 scripts/embed_html_data.py
make plot
```

## License

MIT License — Copyright (c) 2026 psreek-ai. See [LICENSE](LICENSE).
