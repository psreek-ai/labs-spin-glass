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

### Engine 3 — Open-Frontier Even & Odd Skew-Bridge MTS-BO Hunter (`labs_open_hunter.cpp`, $N = 72..105$)

Following the Dec 23, 2026 exact certification of $N = 67..71$ (`arXiv:2612.40087`), **$N = 72$ is the smallest open LABS length on Earth**, and even lengths $N \ge 72$ admit **no skew-symmetric subspace** ($C_{\text{odd}} \equiv 0$ is impossible for even $N$). [`labs_open_hunter.cpp`](labs_open_hunter.cpp) combines branchless zero-padded $O(N)$-incremental Tabu Search (`~130M–188M` spin-flip evals/sec on 4 cores), $G_8$-aligned memetic crossover, guided break-out perturbations, and **Adjacent-Odd Skew-Bridge Seeding** (mining $N \pm 1$ skew elites, appending/trimming a boundary spin, and breaking out in full $2^N$ unconstrained space) in `70.5 s` total across 14 open lengths:

| $N$ | Parity | Best $E$ | Merit Factor $F$ | 2026 Published Record $E_{\text{rec}}$ ($F_{\text{rec}}$) | Gap $\Delta E$ | Symmetry | Move Evals (M) | Time (s) | Honest Verdict |
|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|:---|
| **72** | Even | **332** | 7.807 | 300 (8.640) | `+32` | NonSkew | 507.9 | 5.0 | Smallest open LABS length (`-16` better than unseeded MTS) |
| **73** | Odd | **348** | 7.657 | 308 (8.651) | `+40` | Skew | 460.7 | 4.5 | Open odd frontier |
| **74** | **Even** | **341** | **8.029** | **341 (8.029)** | **`+0`** | NonSkew | 550.0 | 5.5 | **TIED 22-YEAR WORLD RECORD** (`Knauer 2004`; confirmed by `2.83B`-eval probe) |
| **75** | Odd | **341** | **8.248** | 329 (8.549) | `+12` | Skew | 450.5 | 4.5 | Matches exact skew optimum (`+12` from non-skew record) |
| **76** | Even | **398** | 7.256 | 334 (8.647) | `+64` | NonSkew | 487.6 | 5.0 | Open even frontier |
| **78** | Even | **419** | 7.260 | 347 (8.767) | `+72` | NonSkew | 465.5 | 5.0 | Skew-bridge dropped energy `-40` vs unseeded MTS |
| **80** | Even | **420** | 7.619 | 352 (9.091) | `+68` | NonSkew | 445.5 | 5.0 | Skew-bridge dropped energy `-32` vs unseeded MTS |
| **81** | Odd | **400** | **8.201** | 372 (8.819) | `+28` | Skew | 376.8 | 4.5 | Matches exact skew optimum (`+28` from non-skew record) |
| **84** | Even | **446** | **7.910** | 430 (8.205) | **`+16`** | NonSkew | 463.4 | 5.5 | Within 4 mod-4 steps of 2004 record (`-72` better than unseeded!) |
| **90** | Even | **549** | 7.377 | 453 (8.940) | `+96` | NonSkew | 388.4 | 5.0 | Skew-bridge dropped energy `-88` vs unseeded MTS |
| **95** | Odd | **535** | **8.435** | 479 (9.421) | `+56` | Skew | 366.2 | 5.0 | High-merit open odd sequence (`F = 8.435`) |
| **100** | Even | **714** | 7.003 | 578 (8.651) | `+136` | NonSkew | 515.4 | 6.0 | Classic $2^{100}$ spin-glass benchmark (`-72` better than unseeded!) |
| **101** | Odd | **618** | **8.253** | 578 (8.824) | `+40` | Skew | 419.6 | 5.0 | High-merit open odd sequence (`F = 8.253`) |
| **105** | Odd | **732** | 7.531 | 620 (8.891) | `+112` | Skew | 381.1 | 5.0 | Open odd frontier out to $N = 105$ |

### Engine 4 — AVX-512 Pure `lssOrel` Bloom-SAW + `xLastovka` Flood-Fill (`labs_record_breaker.cpp` & `labs_xlastovka_strike.cpp`, $N = 121..154$)

Targeting the unexplored even-length gap between GPU Tabu benchmarks ($N \le 120$) and Dimitrov's long-sequence append frontier ($N \ge 172$)—where even records have stood since **Knauer (2004)**—we engineered a **dual-array forward+mirror branchless AVX-512** kernel (`pad[3N]` + `rev[3N]`, contiguous `+1`-stride SIMD), an exact **even-lag-only $O(N/2)$ skew-symmetric kernel** (`~165M skew-evals/sec` on 4 cores; `7,500`-flip exact audit `0` discrepancies), a **512 KB L2-resident 3-hash Bloom-filter Self-Avoiding Walk (`lssOrel`)**, and **best-first priority-queue flood-fill (`xLastovka`)** around multi-offset skew bridges ($N \pm 1, N \pm 3$):

| $N$ | Parity | Best $E$ | Merit Factor $F$ | 2026 Published Record $E_{\text{rec}}$ ($F_{\text{rec}}$) | Gap $\Delta E$ | Symmetry | Honest Verdict |
|---:|:---:|---:|---:|---:|---:|:---:|:---|
| **121** | Odd | **844** | **8.674** | 794 (9.220) | `+50` | Skew | Pure `lssOrel` Bloom-SAW (`-104` vs kick-Tabu; discovered in 2.6 s) |
| **122** | **Even** | **885** | **8.409** | **885 (8.409)** | **`+0`** | NonSkew | **TIED 22-YEAR WORLD RECORD** (`Knauer 2004`; 40k-node `xLastovka` confirmed `E = 885` basin!) |
| **123** | Odd | **901** | **8.396** | 865 (8.745) | `+36` | Skew | Pure `lssOrel` Bloom-SAW (`-72` vs kick-Tabu) |
| **124** | **Even** | **942** | **8.161** | **922 (8.338)** | **`+20`** | NonSkew | Within `2.1%` (`5` mod-4 steps) of 22-year Knauer 2004 record! |
| **125** | Odd | **934** | **8.365** | 894 (8.739) | `+40` | Skew | Pure `lssOrel` Bloom-SAW |
| **140** | Even | **1286** | 7.621 | 1178 (8.319) | `+108` | NonSkew | Skew-Bridge + `lssOrel` (`-60` vs kick-Tabu) |
| **141** | Odd | **1302** | 7.635 | 1126 (8.828) | `+176` | Skew | `2^{71}` skew subspace (`-56` vs kick-Tabu) |
| **142** | Even | **1395** | 7.227 | 1235 (8.164) | `+160` | NonSkew | Weakest 2004 even record in `122..170`; `-64` vs kick-Tabu |
| **144** | Even | **1332** | 7.784 | 1248 (8.308) | `+84` | NonSkew | `-208` energy drop from pure `lssOrel` Skew-Bridge! |
| **152** | Even | **1648** | 7.010 | 1388 (8.323) | `+260` | NonSkew | Open long-even frontier |
| **153** | Odd | **1548** | 7.561 | 1340 (8.735) | `+208` | Skew | `-168` energy drop from pure `lssOrel` Bloom-SAW |
| **154** | Even | **1621** | 7.315 | 1429 (8.298) | `+192` | NonSkew | `-96` energy drop from pure `lssOrel` Skew-Bridge |

*(Every single sequence in [`labs_results.json`](labs_results.json) and [`labs_open_results.json`](labs_open_results.json) — **45 verified records across 43 distinct lengths `N = 10..154`** — is independently audited in pure Python $O(N^2)$ by [`scripts/embed_html_data.py`](scripts/embed_html_data.py), confirming exact $C_k$, $E(s)$, $F(s)$, and $E(s) \equiv \lfloor N/2 \rfloor \pmod 4$.)*

---

## Brutally Honest Notes: Exact Proof vs. Heuristic Discovery

1. **Certified Exact vs. Unproven Heuristic:** Only Engine 1 ($N \le 27$) provides a **mathematical proof of global optimality**. Engines 2–4 ($N = 31..154$) are stochastic metaheuristics: even when they match proven optima ($N = 31, 41, 51, 67, 71$) or **blind-tie two 22-year open even-length world records ($N = 74, E = 341$ and $N = 122, E = 885$)**, they establish constructive **upper bounds** on $E^*(N)$, never lower-bound certificates.
2. **Why Pure `lssOrel` Bloom-SAW Crushes Kick-Tabu (and Why Breaking $N \ge 122$ Strictly Needs Deeper Skew Valleys):** Replacing destructive random multi-flip kicks with cycle-free `lssOrel` Self-Avoiding Walks dropped odd skew energies by `56–168` points across `N = 121..155`, immediately bridging `N = 121 (E = 844)` to tie Knauer's 2004 **`N = 122 (E = 885, F = 8.409)`** record and pushing **`N = 124`** to **`E = 942`** (`+20` from `922`). However, `40,000`-node `xLastovka` priority-queue flood-fill around `N = 122 (E = 885)` found zero lower states inside that basin: strictly beating `E < 885` at `N = 122` or `E < 1235` at `N = 142` requires reaching deeper $F \ge 9.0$ odd skew valleys ($O(1.34^{N/2})$ effort — GPU-hour territory per `arXiv:2607.09688v1`).
3. **Why Non-Skew Odd Optima ($N = 61, 75, 81$) & $N = 100$ Remain Hard:** At $N = 61, 75, 81$, the global best sequences are isolated *non-skew* basins (`E = 226, 329, 372`) sitting below the skew optima (`230, 341, 400`); finding those non-skew needles in $2^{75}$–$2^{100}$ typically requires massive GPU-cluster MTS (`Zhang et al., 2025`).
4. **CPU Scaling Limit of Exact B&B:** Our single-lag outside-in relaxation scales roughly as $O(1.8^N)$ on CPU—fast enough to certify $N = 27$ in 42 ms, while pushing exact proofs to $N = 67..71$ requires coupled dual-multiplier relaxations on GPUs (`arXiv:2612.40087`).

---

## Quick Start

```bash
# Build all C++17 + OpenMP engines (zero external dependencies)
make

# Run Engine 1 Exact Prover (N=10..27) + Engine 2 MTS (N=31..81)
./labs_solver

# Run Engine 3 Open-Frontier Skew-Bridge MTS-BO Hunter (N=72..105)
make hunt

# Run Engine 4 AVX-512 Pure lssOrel Bloom-SAW (N=121..154) & xLastovka Strike (N=122, 124)
make record-breaker
make xlastovka

# Independently verify all 45 sequence records in Python O(N^2) and update index.html + plot
make verify
make plot
```

## License

MIT License — Copyright (c) 2026 psreek-ai. See [LICENSE](LICENSE).
