// ============================================================================
// LABS / Bernasconi Spin-Glass Solver (C++17 + OpenMP, Zero External Libs)
//
// Engine 1: Exact 8-Fold Symmetry-Pruned Outside-In Branch-and-Bound Prover
//           with Exact Incremental Lower-Bound Pruning + Mod-4 Energy Invariant
// Engine 2: 4-Core OpenMP Memetic Steepest-Descent Tabu Search (MTS) with
//           O(N) Incremental Autocorrelation & Delta-E Updates (Skew-Symmetric
//           + Unconstrained Modes)
//
// Problem:  Minimize E(s) = sum_{k=1}^{N-1} C_k(s)^2
//           where C_k(s) = sum_{i=0}^{N-1-k} s_i s_{i+k},  s_i in {-1, +1}
//           Merit Factor F(s) = N^2 / (2 * E(s))
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <omp.h>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

// ----------------------------------------------------------------------------
// Core Exact LABS Evaluation (Naive O(N^2) ground truth)
// ----------------------------------------------------------------------------
struct LabsEval {
    int64_t energy;
    vector<int> C; // 1-indexed: C[1..N-1]
};

static LabsEval eval_naive(const vector<int8_t>& s) {
    const int N = static_cast<int>(s.size());
    vector<int> C(N, 0);
    int64_t E = 0;
    for (int k = 1; k < N; ++k) {
        int sum = 0;
        for (int i = 0; i < N - k; ++i) {
            sum += static_cast<int>(s[i]) * static_cast<int>(s[i + k]);
        }
        C[k] = sum;
        E += static_cast<int64_t>(sum) * sum;
    }
    return {E, C};
}

static bool is_skew_symmetric(const vector<int8_t>& s) {
    const int N = static_cast<int>(s.size());
    if (N % 2 == 0) return false;
    const int m = N / 2;
    for (int j = 1; j <= m; ++j) {
        int8_t expected = (j & 1) ? static_cast<int8_t>(-s[m - j]) : s[m - j];
        if (s[m + j] != expected) return false;
    }
    return true;
}

static string spins_to_pm(const vector<int8_t>& s) {
    string out;
    out.reserve(s.size());
    for (int8_t v : s) out.push_back(v > 0 ? '+' : '-');
    return out;
}

static string spins_to_bits(const vector<int8_t>& s) {
    string out;
    out.reserve(s.size());
    for (int8_t v : s) out.push_back(v > 0 ? '1' : '0');
    return out;
}

static double merit_factor(int N, int64_t E) {
    return (static_cast<double>(N) * static_cast<double>(N)) / (2.0 * static_cast<double>(E));
}

// ----------------------------------------------------------------------------
// Fast xorshift64* PRNG (thread-local, deterministic per seed)
// ----------------------------------------------------------------------------
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    inline int next_int(int bound) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(bound));
    }
    inline double next_double() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

// ----------------------------------------------------------------------------
// Exact O(N) Incremental Single-Spin & Skew-Pair Delta-E and C_k Updates
// ----------------------------------------------------------------------------

// Computes exact Delta-E for flipping s[i] in O(N), without modifying s or C.
static inline int64_t delta_E_single(const int8_t* __restrict s,
                                     const int* __restrict C,
                                     int N, int i) {
    const int si = s[i];
    const int max_k = (i > N - 1 - i) ? i : (N - 1 - i);
    int64_t dE = 0;
    for (int k = 1; k <= max_k; ++k) {
        int sum_partners = 0;
        if (i - k >= 0) sum_partners += s[i - k];
        if (i + k < N)  sum_partners += s[i + k];
        if (sum_partners != 0) {
            const int dC = -2 * si * sum_partners;
            dE += static_cast<int64_t>(dC) * (2 * C[k] + dC);
        }
    }
    return dE;
}

// Applies single-spin flip s[i] -> -s[i] and updates C[1..N-1] in O(N).
// Returns exact Delta-E.
static inline int64_t apply_flip_single(int8_t* __restrict s,
                                        int* __restrict C,
                                        int N, int i) {
    const int si = s[i];
    const int max_k = (i > N - 1 - i) ? i : (N - 1 - i);
    int64_t dE = 0;
    for (int k = 1; k <= max_k; ++k) {
        int sum_partners = 0;
        if (i - k >= 0) sum_partners += s[i - k];
        if (i + k < N)  sum_partners += s[i + k];
        if (sum_partners != 0) {
            const int dC = -2 * si * sum_partners;
            dE += static_cast<int64_t>(dC) * (2 * C[k] + dC);
            C[k] += dC;
        }
    }
    s[i] = static_cast<int8_t>(-si);
    return dE;
}

// For odd N = 2m+1, skew-symmetric sequence satisfies s[m+j] = (-1)^j s[m-j].
// Therefore C[k] == 0 identically for all odd k!
// Flipping parameter j in {1..m} flips BOTH a = m-j and b = m+j simultaneously.
// Computes exact Delta-E in O(N/2) (only even k).
static inline int64_t delta_E_skew_pair(const int8_t* __restrict s,
                                        const int* __restrict C,
                                        int N, int a, int b) {
    const int sa = s[a];
    const int sb = s[b];
    const int diff = b - a; // always even (2j)
    int64_t dE = 0;
    for (int k = 2; k < N; k += 2) {
        int dC = 0;
        int pa = 0;
        if (a - k >= 0) pa += s[a - k];
        if (a + k < N)  pa += s[a + k];
        if (pa != 0) dC += -2 * sa * pa;

        int pb = 0;
        if (b - k >= 0) pb += s[b - k];
        if (b + k < N)  pb += s[b + k];
        if (pb != 0) dC += -2 * sb * pb;

        // Interaction term s[a]*s[b] at lag k = b - a is unaffected when both flip,
        // but was subtracted by -2*sa*sb twice above. Add +4*sa*sb to cancel.
        if (k == diff) dC += 4 * sa * sb;

        if (dC != 0) {
            dE += static_cast<int64_t>(dC) * (2 * C[k] + dC);
        }
    }
    return dE;
}

// Applies skew-symmetric pair flip (a, b) and updates C[even k] in O(N/2).
static inline int64_t apply_flip_skew_pair(int8_t* __restrict s,
                                           int* __restrict C,
                                           int N, int a, int b) {
    const int sa = s[a];
    const int sb = s[b];
    const int diff = b - a;
    int64_t dE = 0;
    for (int k = 2; k < N; k += 2) {
        int dC = 0;
        int pa = 0;
        if (a - k >= 0) pa += s[a - k];
        if (a + k < N)  pa += s[a + k];
        if (pa != 0) dC += -2 * sa * pa;

        int pb = 0;
        if (b - k >= 0) pb += s[b - k];
        if (b + k < N)  pb += s[b + k];
        if (pb != 0) dC += -2 * sb * pb;

        if (k == diff) dC += 4 * sa * sb;

        if (dC != 0) {
            dE += static_cast<int64_t>(dC) * (2 * C[k] + dC);
            C[k] += dC;
        }
    }
    s[a] = static_cast<int8_t>(-sa);
    s[b] = static_cast<int8_t>(-sb);
    return dE;
}

// ----------------------------------------------------------------------------
// Self-Test 1: Verify O(N) Incremental Updates vs Naive O(N^2) (0 Discrepancies)
// ----------------------------------------------------------------------------
struct IncVerifyResult {
    int64_t total_checks;
    int64_t discrepancies;
};

static IncVerifyResult verify_incremental_updates() {
    Rng rng(20261230ULL);
    int64_t total_checks = 0;
    int64_t discrepancies = 0;

    vector<int> test_sizes = {10, 13, 19, 27, 41, 61, 75, 81};
    for (int N : test_sizes) {
        // Test unconstrained single-spin updates
        vector<int8_t> s(N);
        for (int i = 0; i < N; ++i) s[i] = (rng.next_u64() & 1) ? 1 : -1;
        auto ev = eval_naive(s);
        int64_t E = ev.energy;
        vector<int> C = ev.C;

        for (int step = 0; step < 500; ++step) {
            int i = rng.next_int(N);
            int64_t pred_dE = delta_E_single(s.data(), C.data(), N, i);
            int64_t applied_dE = apply_flip_single(s.data(), C.data(), N, i);
            E += applied_dE;

            auto truth = eval_naive(s);
            ++total_checks;
            if (pred_dE != applied_dE || E != truth.energy || C != truth.C) {
                ++discrepancies;
            }
        }

        // Test skew-symmetric pair-spin updates for odd N
        if (N % 2 == 1) {
            int m = N / 2;
            s[m] = 1;
            for (int j = 1; j <= m; ++j) {
                int8_t v = (rng.next_u64() & 1) ? 1 : -1;
                s[m - j] = v;
                s[m + j] = (j & 1) ? static_cast<int8_t>(-v) : v;
            }
            ev = eval_naive(s);
            E = ev.energy;
            C = ev.C;

            for (int step = 0; step < 500; ++step) {
                int j = 1 + rng.next_int(m);
                int a = m - j, b = m + j;
                int64_t pred_dE = delta_E_skew_pair(s.data(), C.data(), N, a, b);
                int64_t applied_dE = apply_flip_skew_pair(s.data(), C.data(), N, a, b);
                E += applied_dE;

                auto truth = eval_naive(s);
                ++total_checks;
                if (pred_dE != applied_dE || E != truth.energy || C != truth.C) {
                    ++discrepancies;
                }
            }
        }
    }
    return {total_checks, discrepancies};
}

// ----------------------------------------------------------------------------
// Quick Tabu Search Helper (used both to seed B&B upper bound and inside MTS)
// ----------------------------------------------------------------------------
struct TabuResult {
    int64_t best_E;
    vector<int8_t> best_s;
    int64_t evals;
};

static TabuResult tabu_search_unconstrained(vector<int8_t> s,
                                            int max_iters,
                                            Rng& rng) {
    const int N = static_cast<int>(s.size());
    auto ev = eval_naive(s);
    int64_t E = ev.energy;
    vector<int> C = std::move(ev.C);

    int64_t best_E = E;
    vector<int8_t> best_s = s;

    const int min_tabu = max(2, N / 10);
    const int extra_tabu = max(2, N / 5);
    vector<int> tabu_until(N, 0);
    int64_t evals = 0;

    for (int iter = 1; iter <= max_iters; ++iter) {
        int best_move = -1;
        int64_t best_dE = numeric_limits<int64_t>::max();
        int tie_count = 0;

        for (int i = 0; i < N; ++i) {
            int64_t dE = delta_E_single(s.data(), C.data(), N, i);
            ++evals;
            bool admissible = (tabu_until[i] <= iter) || (E + dE < best_E);
            if (!admissible) continue;
            if (dE < best_dE) {
                best_dE = dE;
                best_move = i;
                tie_count = 1;
            } else if (dE == best_dE) {
                ++tie_count;
                if (rng.next_int(tie_count) == 0) {
                    best_move = i;
                }
            }
        }

        if (best_move < 0) {
            // Fallback if all moves tabu
            best_move = rng.next_int(N);
        }

        int64_t dE = apply_flip_single(s.data(), C.data(), N, best_move);
        E += dE;
        tabu_until[best_move] = iter + min_tabu + rng.next_int(extra_tabu);

        if (E < best_E) {
            best_E = E;
            best_s = s;
        }
    }
    return {best_E, best_s, evals};
}

static vector<int8_t> make_skew_from_half(const vector<int8_t>& half, int N) {
    int m = N / 2;
    vector<int8_t> s(N, 1);
    s[m] = 1;
    for (int j = 1; j <= m; ++j) {
        int8_t v = half[j - 1];
        s[m - j] = v;
        s[m + j] = (j & 1) ? static_cast<int8_t>(-v) : v;
    }
    return s;
}

static TabuResult tabu_search_skew(vector<int8_t> s,
                                   int max_iters,
                                   Rng& rng) {
    const int N = static_cast<int>(s.size());
    const int m = N / 2;
    auto ev = eval_naive(s);
    int64_t E = ev.energy;
    vector<int> C = std::move(ev.C);

    int64_t best_E = E;
    vector<int8_t> best_s = s;

    const int min_tabu = max(2, m / 10);
    const int extra_tabu = max(2, m / 5);
    vector<int> tabu_until(m + 1, 0);
    int64_t evals = 0;

    for (int iter = 1; iter <= max_iters; ++iter) {
        int best_j = -1;
        int64_t best_dE = numeric_limits<int64_t>::max();
        int tie_count = 0;

        for (int j = 1; j <= m; ++j) {
            int64_t dE = delta_E_skew_pair(s.data(), C.data(), N, m - j, m + j);
            ++evals;
            bool admissible = (tabu_until[j] <= iter) || (E + dE < best_E);
            if (!admissible) continue;
            if (dE < best_dE) {
                best_dE = dE;
                best_j = j;
                tie_count = 1;
            } else if (dE == best_dE) {
                ++tie_count;
                if (rng.next_int(tie_count) == 0) {
                    best_j = j;
                }
            }
        }

        if (best_j < 0) best_j = 1 + rng.next_int(m);

        int64_t dE = apply_flip_skew_pair(s.data(), C.data(), N, m - best_j, m + best_j);
        E += dE;
        tabu_until[best_j] = iter + min_tabu + rng.next_int(extra_tabu);

        if (E < best_E) {
            best_E = E;
            best_s = s;
        }
    }
    return {best_E, best_s, evals};
}

// ----------------------------------------------------------------------------
// Exhaustive Brute-Force Solver (zero pruning, zero symmetry) for Verification
// ----------------------------------------------------------------------------
static pair<int64_t, vector<int8_t>> solve_brute_force(int N) {
    // Fix s[0] = +1 only? No: test ALL 2^N sequences? Wait: for N=19, 2^19 = 524288
    // takes < 0.05s across 4 threads even without fixing s[0]! Let's test ALL 2^N!
    const uint64_t total = 1ULL << N;
    int64_t global_best_E = numeric_limits<int64_t>::max();
    uint64_t global_best_mask = 0;

    #pragma omp parallel
    {
        int64_t local_best_E = numeric_limits<int64_t>::max();
        uint64_t local_best_mask = 0;
        int8_t s[32];

        #pragma omp for schedule(static)
        for (uint64_t mask = 0; mask < total; ++mask) {
            for (int i = 0; i < N; ++i) {
                s[i] = ((mask >> i) & 1ULL) ? 1 : -1;
            }
            int64_t E = 0;
            for (int k = 1; k < N; ++k) {
                int sum = 0;
                for (int i = 0; i < N - k; ++i) {
                    sum += s[i] * s[i + k];
                }
                E += static_cast<int64_t>(sum) * sum;
            }
            if (E < local_best_E) {
                local_best_E = E;
                local_best_mask = mask;
            }
        }

        #pragma omp critical
        {
            if (local_best_E < global_best_E) {
                global_best_E = local_best_E;
                global_best_mask = local_best_mask;
            }
        }
    }

    vector<int8_t> best_s(N);
    for (int i = 0; i < N; ++i) {
        best_s[i] = ((global_best_mask >> i) & 1ULL) ? 1 : -1;
    }
    return {global_best_E, best_s};
}

// ----------------------------------------------------------------------------
// Engine 1: Exact 8-Fold Symmetry-Pruned Outside-In Branch-and-Bound Prover
// ----------------------------------------------------------------------------
//
// Mathematical Guarantees:
// 1. 8-Fold Exact Symmetry Breaking:
//    The symmetry group G of order 8 is generated by:
//      - Negation:             s_i -> -s_i
//      - Alternating negation: s_i -> (-1)^i s_i
//      - Reversal:             s_i -> s_{N-1-i}
//    Negation + Alternating negation uniquely normalize s_0 = +1, s_1 = +1.
//    The unique involution g_R in {I, Neg, Alt, Neg*Alt} * Rev preserving
//    s_0 = +1, s_1 = +1 maps:
//      g_R(s)_i = s_{N-1} * s_{N-1-i}  (for even i)
//      g_R(s)_i = s_{N-2} * s_{N-1-i}  (for odd  i)
//    We enforce s >=_lex g_R(s) in outside-in order (s_0, s_{N-1}, s_1, s_{N-2}, ...),
//    which visits at least one canonical representative of every orbit.
//
// 2. Exact Lower Bound at Depth p (p outer pairs assigned: 0..p-1 and N-p..N-1):
//    For each lag k in 1..N-1, let D_k be the exact sum of all determined pairs
//    and u_k be the exact number of undetermined pairs. Since each undetermined
//    product is in {-1, +1} and C_k === (N-k) (mod 2):
//      min |C_k| = (|D_k| > u_k) ? (|D_k| - u_k) : ((N - k) & 1)
//      LB = sum_{k=1}^{N-1} (min |C_k|)^2  <=  E(s).
//
// 3. Exact Mod-4 Energy Invariant:
//    For every binary sequence of length N, C_k^2 === (N-k) mod 2 (mod 4),
//    hence E(s) === floor(N/2) (mod 4).
//    Therefore, given any valid incumbent with energy best_E, any strictly
//    better sequence must satisfy E(s) <= best_E - 4.
//    Thus pruning whenever LB > best_E - 4 is 100% mathematically sound!
// ----------------------------------------------------------------------------

struct BnBResult {
    int N;
    int64_t optimal_E;
    double merit;
    vector<int8_t> optimal_s;
    vector<int> C;
    uint64_t nodes_visited;
    double elapsed_sec;
    double prune_ratio;
};

struct BnBTask {
    int p;
    bool sym_decided;
    int8_t s[64];
    int16_t D[64];
};

class ExactLabsProver {
public:
    int N;
    int half; // floor(N/2), number of outer pairs
    bool is_odd;
    int16_t u_table[34][64]; // u_table[p][k] = undetermined count at depth p (p pairs assigned)
    int16_t parity[64];      // (N - k) & 1

    atomic<int64_t> global_best_E;
    vector<int8_t> global_best_s;

    explicit ExactLabsProver(int n) : N(n), half(n / 2), is_odd((n & 1) != 0) {
        for (int k = 1; k < N; ++k) {
            parity[k] = static_cast<int16_t>((N - k) & 1);
        }
        for (int p = 0; p <= half; ++p) {
            for (int k = 1; k < N; ++k) {
                int ll_rr = 2 * max(0, p - k);
                int lr = max(0, min(p, N - k) - max(0, N - p - k));
                int determined = ll_rr + lr;
                u_table[p][k] = static_cast<int16_t>((N - k) - determined);
            }
        }
    }

    // Compute exact lower bound at depth p (pairs 0..p-1 assigned)
    inline int64_t compute_lb(const int16_t* __restrict D, int p) const {
        const int16_t* __restrict u = u_table[p];
        int64_t lb = 0;
        for (int k = 1; k < N; ++k) {
            int ad = D[k] >= 0 ? D[k] : -D[k];
            int uk = u[k];
            int b = (ad > uk) ? (ad - uk) : parity[k];
            lb += static_cast<int64_t>(b) * b;
        }
        return lb;
    }

    // Update D when assigning pair (s[p], s[N-1-p]) given 0..p-1 and N-p..N-1 assigned
    inline void add_pair(const int8_t* __restrict s, int16_t* __restrict D, int p) const {
        const int sp = s[p];
        const int sr = s[N - 1 - p];
        for (int j = 0; j < p; ++j) {
            D[p - j] += static_cast<int16_t>(s[j] * sp + sr * s[N - 1 - j]);
            D[N - 1 - p - j] += static_cast<int16_t>(sp * s[N - 1 - j] + s[j] * sr);
        }
        D[N - 1 - 2 * p] += static_cast<int16_t>(sp * sr);
    }

    inline void remove_pair(const int8_t* __restrict s, int16_t* __restrict D, int p) const {
        const int sp = s[p];
        const int sr = s[N - 1 - p];
        for (int j = 0; j < p; ++j) {
            D[p - j] -= static_cast<int16_t>(s[j] * sp + sr * s[N - 1 - j]);
            D[N - 1 - p - j] -= static_cast<int16_t>(sp * s[N - 1 - j] + s[j] * sr);
        }
        D[N - 1 - 2 * p] -= static_cast<int16_t>(sp * sr);
    }

    // Check g_R symmetry at pair p (for p >= 1)
    // Returns: -1 = prune (s < g_R(s)), 0 = tie (keep checking), +1 = strictly canonical (sym_decided)
    inline int check_sym_pair(const int8_t* s, int p) const {
        if (p == 1) {
            if (!is_odd) {
                // For even N, g_R swaps s[N-1] and s[N-2] while fixing s[0]=s[1]=+1.
                if (s[N - 1] < s[N - 2]) return -1;
                if (s[N - 1] > s[N - 2]) return 1;
                return 0;
            }
            // For odd N, g_R fixes s[0], s[N-1], s[1], s[N-2].
            return 0;
        }
        // For p >= 2:
        // g_R(s)_p       = ((p even) ? s[N-1] : s[N-2]) * s[N-1-p]
        // g_R(s)_{N-1-p} = (((N-1-p) even) ? s[N-1] : s[N-2]) * s[p]
        int8_t sp = s[p];
        int8_t sr = s[N - 1 - p];
        int8_t gp = static_cast<int8_t>(((p & 1) == 0 ? s[N - 1] : s[N - 2]) * sr);
        if (sp < gp) return -1;
        if (sp > gp) return 1;
        int idx_r = N - 1 - p;
        int8_t gr = static_cast<int8_t>(((idx_r & 1) == 0 ? s[N - 1] : s[N - 2]) * sp);
        if (sr < gr) return -1;
        if (sr > gr) return 1;
        return 0;
    }

    void dfs(int p, bool sym_decided, int8_t* s, int16_t* D,
             int64_t& local_best_E, uint64_t& nodes) {
        ++nodes;

        // Refresh local_best_E periodically from atomic global_best_E
        if ((nodes & 255ULL) == 0) {
            int64_t gb = global_best_E.load(memory_order_relaxed);
            if (gb < local_best_E) local_best_E = gb;
        }

        if (p == half) {
            if (!is_odd) {
                // Leaf for even N: all spins assigned, D[k] == C[k]
                int64_t E = 0;
                for (int k = 1; k < N; ++k) E += static_cast<int64_t>(D[k]) * D[k];
                if (E < local_best_E) {
                    update_global(E, s, local_best_E);
                }
            } else {
                // Assign middle spin s[half] in {+1, -1}
                int8_t factor = ((half & 1) == 0) ? s[N - 1] : s[N - 2];
                for (int val = 1; val >= -1; val -= 2) {
                    if (!sym_decided && factor == -1 && val == -1) continue;
                    s[half] = static_cast<int8_t>(val);
                    int64_t E = 0;
                    // For k <= half: D[k] + s[half]*(s[half-k] + s[half+k])
                    // For k >  half: D[k] (middle spin does not participate)
                    for (int k = 1; k <= half; ++k) {
                        int ck = D[k] + val * (s[half - k] + s[half + k]);
                        E += static_cast<int64_t>(ck) * ck;
                    }
                    for (int k = half + 1; k < N; ++k) {
                        E += static_cast<int64_t>(D[k]) * D[k];
                    }
                    if (E < local_best_E) {
                        update_global(E, s, local_best_E);
                    }
                }
            }
            return;
        }

        // Exact mod-4 pruning threshold: any strictly better energy has E <= local_best_E - 4
        const int64_t cutoff = local_best_E - 4;
        if (compute_lb(D, p) > cutoff) return;

        // Branch on (s[p], s[N-1-p])
        if (p == 0) {
            s[0] = 1; // Normalized by negation
            for (int vr = 1; vr >= -1; vr -= 2) {
                s[N - 1] = static_cast<int8_t>(vr);
                add_pair(s, D, 0);
                dfs(1, false, s, D, local_best_E, nodes);
                remove_pair(s, D, 0);
            }
        } else if (p == 1) {
            s[1] = 1; // Normalized by alternating negation
            for (int vr = 1; vr >= -1; vr -= 2) {
                s[N - 2] = static_cast<int8_t>(vr);
                int sc = check_sym_pair(s, 1);
                if (sc < 0) continue;
                add_pair(s, D, 1);
                dfs(2, sc > 0, s, D, local_best_E, nodes);
                remove_pair(s, D, 1);
            }
        } else {
            static const int8_t pairs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            for (int c = 0; c < 4; ++c) {
                s[p] = pairs[c][0];
                s[N - 1 - p] = pairs[c][1];
                bool next_sym = sym_decided;
                if (!sym_decided) {
                    int sc = check_sym_pair(s, p);
                    if (sc < 0) continue;
                    if (sc > 0) next_sym = true;
                }
                add_pair(s, D, p);
                if (compute_lb(D, p + 1) <= local_best_E - 4) {
                    dfs(p + 1, next_sym, s, D, local_best_E, nodes);
                } else {
                    ++nodes; // count pruned child
                }
                remove_pair(s, D, p);
            }
        }
    }

    void update_global(int64_t E, const int8_t* s, int64_t& local_best_E) {
        #pragma omp critical(bnb_best_update)
        {
            if (E < global_best_E.load(memory_order_relaxed)) {
                global_best_E.store(E, memory_order_relaxed);
                global_best_s.assign(s, s + N);
            }
            local_best_E = global_best_E.load(memory_order_relaxed);
        }
    }

    void collect_tasks(int p, int split_depth, bool sym_decided,
                       int8_t* s, int16_t* D, vector<BnBTask>& tasks,
                       int64_t& local_best_E, uint64_t& nodes) {
        ++nodes;
        if (p == split_depth || p == half) {
            BnBTask t;
            t.p = p;
            t.sym_decided = sym_decided;
            memcpy(t.s, s, 64);
            memcpy(t.D, D, sizeof(t.D));
            tasks.push_back(t);
            return;
        }
        if (compute_lb(D, p) > local_best_E - 4) return;

        if (p == 0) {
            s[0] = 1;
            for (int vr = 1; vr >= -1; vr -= 2) {
                s[N - 1] = static_cast<int8_t>(vr);
                add_pair(s, D, 0);
                collect_tasks(1, split_depth, false, s, D, tasks, local_best_E, nodes);
                remove_pair(s, D, 0);
            }
        } else if (p == 1) {
            s[1] = 1;
            for (int vr = 1; vr >= -1; vr -= 2) {
                s[N - 2] = static_cast<int8_t>(vr);
                int sc = check_sym_pair(s, 1);
                if (sc < 0) continue;
                add_pair(s, D, 1);
                collect_tasks(2, split_depth, sc > 0, s, D, tasks, local_best_E, nodes);
                remove_pair(s, D, 1);
            }
        } else {
            static const int8_t pairs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
            for (int c = 0; c < 4; ++c) {
                s[p] = pairs[c][0];
                s[N - 1 - p] = pairs[c][1];
                bool next_sym = sym_decided;
                if (!sym_decided) {
                    int sc = check_sym_pair(s, p);
                    if (sc < 0) continue;
                    if (sc > 0) next_sym = true;
                }
                add_pair(s, D, p);
                if (compute_lb(D, p + 1) <= local_best_E - 4) {
                    collect_tasks(p + 1, split_depth, next_sym, s, D, tasks, local_best_E, nodes);
                }
                remove_pair(s, D, p);
            }
        }
    }

    BnBResult solve() {
        auto t0 = chrono::steady_clock::now();

        // Step 1: Seed tight valid upper bound via quick Tabu Search
        // (100% sound: any witness sequence gives a valid upper bound on E*)
        Rng seed_rng(1337ULL + static_cast<uint64_t>(N) * 97ULL);
        int64_t init_best_E = numeric_limits<int64_t>::max();
        vector<int8_t> init_best_s(N, 1);
        for (int r = 0; r < 8; ++r) {
            vector<int8_t> init(N);
            for (int i = 0; i < N; ++i) init[i] = (seed_rng.next_u64() & 1) ? 1 : -1;
            auto tr = tabu_search_unconstrained(init, 200, seed_rng);
            if (tr.best_E < init_best_E) {
                init_best_E = tr.best_E;
                init_best_s = tr.best_s;
            }
        }
        global_best_E.store(init_best_E, memory_order_relaxed);
        global_best_s = init_best_s;

        // Step 2: Generate parallel frontier tasks at depth split_depth
        int split_depth = min(half, (N >= 21) ? 5 : 3);
        int8_t root_s[64] = {};
        int16_t root_D[64] = {};
        vector<BnBTask> tasks;
        uint64_t total_nodes = 0;
        int64_t root_best = init_best_E;

        // Check if incumbent already hits theoretical minimum floor(N/2) (e.g. Barker N=11, 13)
        if (init_best_E > (N / 2)) {
            collect_tasks(0, split_depth, false, root_s, root_D, tasks, root_best, total_nodes);

            #pragma omp parallel reduction(+:total_nodes)
            {
                uint64_t local_nodes = 0;
                int64_t local_best = global_best_E.load(memory_order_relaxed);

                #pragma omp for schedule(dynamic, 1)
                for (size_t idx = 0; idx < tasks.size(); ++idx) {
                    BnBTask t = tasks[idx];
                    local_best = global_best_E.load(memory_order_relaxed);
                    dfs(t.p, t.sym_decided, t.s, t.D, local_best, local_nodes);
                }
                total_nodes += local_nodes;
            }
        } else {
            total_nodes = 1; // Proven optimal immediately by parity lower bound floor(N/2)
        }

        auto t1 = chrono::steady_clock::now();
        double elapsed = chrono::duration<double>(t1 - t0).count();

        // Final naive verification of certified ground state
        auto verified = eval_naive(global_best_s);
        if (verified.energy != global_best_E.load()) {
            cerr << "FATAL: Exact prover energy mismatch for N=" << N << "!\n";
            exit(1);
        }

        double space = pow(2.0, static_cast<double>(N));
        double prune_ratio = 1.0 - (static_cast<double>(total_nodes) / space);
        if (prune_ratio < 0.0) prune_ratio = 0.0;

        return {
            N,
            verified.energy,
            merit_factor(N, verified.energy),
            global_best_s,
            verified.C,
            total_nodes,
            elapsed,
            prune_ratio
        };
    }
};

// ----------------------------------------------------------------------------
// Engine 2: 4-Core OpenMP Memetic Steepest-Descent Tabu Search (MTS)
// ----------------------------------------------------------------------------
struct MtsResult {
    int N;
    int64_t best_E;
    double merit;
    vector<int8_t> best_s;
    vector<int> C;
    bool best_is_skew;
    int64_t best_skew_E;
    int64_t best_unconstrained_E;
    int64_t total_evals;
    double elapsed_sec;
};

static vector<int8_t> align_parent_g8(const vector<int8_t>& p1, const vector<int8_t>& p2) {
    const int N = static_cast<int>(p1.size());
    int best_dot = -N - 1;
    vector<int8_t> best_cand(N);
    vector<int8_t> cand(N);
    for (int rev = 0; rev < 2; ++rev) {
        for (int alt = 0; alt < 2; ++alt) {
            for (int neg = 0; neg < 2; ++neg) {
                int dot = 0;
                for (int i = 0; i < N; ++i) {
                    int8_t v = rev ? p2[N - 1 - i] : p2[i];
                    if (alt && (i & 1)) v = static_cast<int8_t>(-v);
                    if (neg) v = static_cast<int8_t>(-v);
                    cand[i] = v;
                    dot += p1[i] * v;
                }
                if (dot > best_dot) {
                    best_dot = dot;
                    best_cand = cand;
                }
            }
        }
    }
    return best_cand;
}

static vector<int8_t> align_half_skew(const vector<int8_t>& p1, const vector<int8_t>& p2) {
    const int m = static_cast<int>(p1.size());
    int dot_pos = 0, dot_alt = 0;
    for (int j = 0; j < m; ++j) {
        dot_pos += p1[j] * p2[j];
        int8_t va = ((j + 1) & 1) ? static_cast<int8_t>(-p2[j]) : p2[j];
        dot_alt += p1[j] * va;
    }
    if (dot_alt > dot_pos) {
        vector<int8_t> out(m);
        for (int j = 0; j < m; ++j) {
            out[j] = ((j + 1) & 1) ? static_cast<int8_t>(-p2[j]) : p2[j];
        }
        return out;
    }
    return p2;
}

static vector<int8_t> uniform_or_onepoint_crossover(const vector<int8_t>& p1,
                                                    const vector<int8_t>& p2,
                                                    Rng& rng) {
    const int n = static_cast<int>(p1.size());
    vector<int8_t> child(n);
    if (rng.next_u64() & 1ULL) {
        int cut = 1 + rng.next_int(n - 1);
        for (int i = 0; i < cut; ++i) child[i] = p1[i];
        for (int i = cut; i < n; ++i) child[i] = p2[i];
    } else {
        for (int i = 0; i < n; ++i) {
            child[i] = (rng.next_u64() & 1ULL) ? p1[i] : p2[i];
        }
    }
    return child;
}

static MtsResult run_memetic_tabu_search(int N, double skew_budget_sec, double uncon_budget_sec) {
    auto t_start = chrono::steady_clock::now();
    int64_t total_evals = 0;

    // ------------------------------------------------------------------
    // Phase 2A: 4-Core OpenMP Skew-Symmetric Memetic Tabu Search (odd N)
    // ------------------------------------------------------------------
    int64_t global_skew_E = numeric_limits<int64_t>::max();
    vector<int8_t> global_skew_s;
    vector<vector<int8_t>> elite_skew_pool;

    if (N % 2 == 1 && skew_budget_sec > 0.0) {
        const int m = N / 2;
        const int pop_size = 64;

        #pragma omp parallel reduction(+:total_evals)
        {
            int tid = omp_get_thread_num();
            Rng rng(0xCAFEBABE12345678ULL ^ (static_cast<uint64_t>(N) * 1000003ULL)
                                            ^ (static_cast<uint64_t>(tid + 1) * 0x9e3779b97f4a7c15ULL));
            int64_t local_evals = 0;

            vector<vector<int8_t>> pop(pop_size, vector<int8_t>(m));
            vector<int64_t> pop_E(pop_size);

            int64_t best_E = numeric_limits<int64_t>::max();
            vector<int8_t> best_s;
            int best_idx = 0;

            for (int idx = 0; idx < pop_size; ++idx) {
                for (int j = 0; j < m; ++j) pop[idx][j] = (rng.next_u64() & 1ULL) ? 1 : -1;
                auto full_s = make_skew_from_half(pop[idx], N);
                auto tr = tabu_search_skew(full_s, max(120, 4 * m), rng);
                local_evals += tr.evals;
                for (int j = 1; j <= m; ++j) pop[idx][j - 1] = tr.best_s[m - j];
                pop_E[idx] = tr.best_E;
                if (tr.best_E < best_E) {
                    best_E = tr.best_E;
                    best_s = tr.best_s;
                    best_idx = idx;
                }
            }

            auto phase_t0 = chrono::steady_clock::now();
            while (chrono::duration<double>(chrono::steady_clock::now() - phase_t0).count() < skew_budget_sec) {
                vector<int8_t> child_half;
                if (rng.next_double() < 0.85) {
                    int a = rng.next_int(pop_size), b = rng.next_int(pop_size);
                    int p1 = (pop_E[a] <= pop_E[b]) ? a : b;
                    int c = rng.next_int(pop_size), d = rng.next_int(pop_size);
                    int p2 = (pop_E[c] <= pop_E[d]) ? c : d;
                    auto aligned_p2 = align_half_skew(pop[p1], pop[p2]);
                    child_half = uniform_or_onepoint_crossover(pop[p1], aligned_p2, rng);
                    for (int j = 0; j < m; ++j) {
                        if (rng.next_int(m) == 0) child_half[j] = static_cast<int8_t>(-child_half[j]);
                    }
                } else if (rng.next_double() < 0.65) {
                    int pick = (rng.next_u64() & 1ULL) ? best_idx : rng.next_int(pop_size);
                    child_half = pop[pick];
                    int flips = max(2, m / 5);
                    for (int f = 0; f < flips; ++f) {
                        int pos = rng.next_int(m);
                        child_half[pos] = static_cast<int8_t>(-child_half[pos]);
                    }
                } else {
                    child_half.resize(m);
                    for (int j = 0; j < m; ++j) child_half[j] = (rng.next_u64() & 1ULL) ? 1 : -1;
                }

                int iters = (rng.next_int(6) == 0) ? max(400, 12 * m) : (2 * m + rng.next_int(max(20, 4 * m)));
                auto full_s = make_skew_from_half(child_half, N);
                auto tr = tabu_search_skew(full_s, iters, rng);
                local_evals += tr.evals;

                vector<int8_t> improved_half(m);
                for (int j = 1; j <= m; ++j) improved_half[j - 1] = tr.best_s[m - j];

                bool duplicate = false;
                int worst_idx = (best_idx == 0) ? 1 : 0;
                for (int idx = 0; idx < pop_size; ++idx) {
                    if (pop_E[idx] == tr.best_E && pop[idx] == improved_half) {
                        duplicate = true;
                        break;
                    }
                    if (idx != best_idx && pop_E[idx] > pop_E[worst_idx]) worst_idx = idx;
                }
                if (!duplicate) {
                    int rep = worst_idx;
                    if (tr.best_E >= pop_E[worst_idx]) {
                        rep = rng.next_int(pop_size);
                        if (rep == best_idx) rep = worst_idx;
                    }
                    pop[rep] = std::move(improved_half);
                    pop_E[rep] = tr.best_E;
                    if (tr.best_E < best_E) {
                        best_E = tr.best_E;
                        best_s = tr.best_s;
                        best_idx = rep;
                    }
                } else if (tr.best_E < best_E) {
                    best_E = tr.best_E;
                    best_s = tr.best_s;
                }
            }

            total_evals += local_evals;

            #pragma omp critical(mts_skew_merge)
            {
                if (!best_s.empty()) elite_skew_pool.push_back(best_s);
                if (best_E < global_skew_E) {
                    global_skew_E = best_E;
                    global_skew_s = best_s;
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Phase 2B: 4-Core OpenMP Unconstrained Memetic Tabu Search
    //   Threads 0,1: 100% pure unconstrained islands (prevents skew takeover)
    //   Threads 2,3: hybrid islands seeded with perturbed skew elites
    // ------------------------------------------------------------------
    int64_t global_uncon_E = numeric_limits<int64_t>::max();
    vector<int8_t> global_uncon_s;

    {
        const int pop_size = 64;

        #pragma omp parallel reduction(+:total_evals)
        {
            int tid = omp_get_thread_num();
            Rng rng(0xFEEDFACE87654321ULL ^ (static_cast<uint64_t>(N) * 999983ULL)
                                            ^ (static_cast<uint64_t>(tid + 1) * 0x517cc1b727220a95ULL));
            int64_t local_evals = 0;

            vector<vector<int8_t>> pop(pop_size, vector<int8_t>(N));
            vector<int64_t> pop_E(pop_size);

            int64_t best_E = numeric_limits<int64_t>::max();
            vector<int8_t> best_s;
            int best_idx = 0;

            const bool use_skew_seed = (!elite_skew_pool.empty() && (tid >= 2));

            for (int idx = 0; idx < pop_size; ++idx) {
                vector<int8_t> init(N);
                if (use_skew_seed && idx < pop_size / 4) {
                    init = elite_skew_pool[idx % elite_skew_pool.size()];
                    int flips = 1 + rng.next_int(max(2, N / 8));
                    for (int f = 0; f < flips; ++f) {
                        int pos = rng.next_int(N);
                        init[pos] = static_cast<int8_t>(-init[pos]);
                    }
                } else {
                    for (int i = 0; i < N; ++i) init[i] = (rng.next_u64() & 1ULL) ? 1 : -1;
                }
                auto tr = tabu_search_unconstrained(init, max(150, 4 * N), rng);
                local_evals += tr.evals;
                pop[idx] = std::move(tr.best_s);
                pop_E[idx] = tr.best_E;
                if (tr.best_E < best_E) {
                    best_E = tr.best_E;
                    best_s = pop[idx];
                    best_idx = idx;
                }
            }

            auto phase_t0 = chrono::steady_clock::now();
            while (chrono::duration<double>(chrono::steady_clock::now() - phase_t0).count() < uncon_budget_sec) {
                vector<int8_t> child;
                if (rng.next_double() < 0.85) {
                    int a = rng.next_int(pop_size), b = rng.next_int(pop_size);
                    int p1 = (pop_E[a] <= pop_E[b]) ? a : b;
                    int c = rng.next_int(pop_size), d = rng.next_int(pop_size);
                    int p2 = (pop_E[c] <= pop_E[d]) ? c : d;
                    auto aligned_p2 = align_parent_g8(pop[p1], pop[p2]);
                    child = uniform_or_onepoint_crossover(pop[p1], aligned_p2, rng);
                    for (int i = 0; i < N; ++i) {
                        if (rng.next_int(N) == 0) child[i] = static_cast<int8_t>(-child[i]);
                    }
                } else if (rng.next_double() < 0.65) {
                    int pick = (rng.next_u64() & 1ULL) ? best_idx : rng.next_int(pop_size);
                    child = pop[pick];
                    int flips = max(3, N / 6);
                    for (int f = 0; f < flips; ++f) {
                        int pos = rng.next_int(N);
                        child[pos] = static_cast<int8_t>(-child[pos]);
                    }
                } else {
                    child.resize(N);
                    for (int i = 0; i < N; ++i) child[i] = (rng.next_u64() & 1ULL) ? 1 : -1;
                }

                int iters = (rng.next_int(6) == 0) ? max(450, 10 * N) : (2 * N + rng.next_int(max(30, 4 * N)));
                auto tr = tabu_search_unconstrained(child, iters, rng);
                local_evals += tr.evals;

                bool duplicate = false;
                int worst_idx = (best_idx == 0) ? 1 : 0;
                for (int idx = 0; idx < pop_size; ++idx) {
                    if (pop_E[idx] == tr.best_E && pop[idx] == tr.best_s) {
                        duplicate = true;
                        break;
                    }
                    if (idx != best_idx && pop_E[idx] > pop_E[worst_idx]) worst_idx = idx;
                }
                if (!duplicate) {
                    int rep = worst_idx;
                    if (tr.best_E >= pop_E[worst_idx]) {
                        rep = rng.next_int(pop_size);
                        if (rep == best_idx) rep = worst_idx;
                    }
                    pop[rep] = tr.best_s;
                    pop_E[rep] = tr.best_E;
                    if (tr.best_E < best_E) {
                        best_E = tr.best_E;
                        best_s = tr.best_s;
                        best_idx = rep;
                    }
                } else if (tr.best_E < best_E) {
                    best_E = tr.best_E;
                    best_s = tr.best_s;
                }
            }

            total_evals += local_evals;

            #pragma omp critical(mts_uncon_merge)
            {
                if (best_E < global_uncon_E) {
                    global_uncon_E = best_E;
                    global_uncon_s = best_s;
                }
            }
        }
    }

    auto t_end = chrono::steady_clock::now();
    double elapsed = chrono::duration<double>(t_end - t_start).count();

    // Pick overall winner between skew-symmetric and unconstrained
    int64_t final_E = global_uncon_E;
    vector<int8_t> final_s = global_uncon_s;
    if (global_skew_E < final_E) {
        final_E = global_skew_E;
        final_s = global_skew_s;
    }

    // Independent naive O(N^2) verification
    auto verified = eval_naive(final_s);
    if (verified.energy != final_E) {
        cerr << "FATAL: MTS energy mismatch for N=" << N << "!\n";
        exit(1);
    }

    return {
        N,
        verified.energy,
        merit_factor(N, verified.energy),
        final_s,
        verified.C,
        is_skew_symmetric(final_s),
        global_skew_E,
        global_uncon_E,
        total_evals,
        elapsed
    };
}

// ----------------------------------------------------------------------------
// JSON Writer
// ----------------------------------------------------------------------------
static void write_json_results(const string& path,
                               const IncVerifyResult& inc_res,
                               int brute_force_max_N,
                               int brute_force_passed,
                               const vector<BnBResult>& exact_results,
                               const vector<MtsResult>& mts_results) {
    ofstream f(path);
    f << fixed << setprecision(6);
    f << "{\n";
    f << "  \"metadata\": {\n";
    f << "    \"threads\": " << omp_get_max_threads() << ",\n";
    f << "    \"golay_asymptotic_limit\": 12.3248,\n";
    f << "    \"incremental_checks\": " << inc_res.total_checks << ",\n";
    f << "    \"incremental_discrepancies\": " << inc_res.discrepancies << ",\n";
    f << "    \"brute_force_verified_up_to_N\": " << brute_force_max_N << ",\n";
    f << "    \"brute_force_cases_passed\": " << brute_force_passed << "\n";
    f << "  },\n";

    f << "  \"exact_certified\": [\n";
    for (size_t i = 0; i < exact_results.size(); ++i) {
        const auto& r = exact_results[i];
        f << "    {\n";
        f << "      \"N\": " << r.N << ",\n";
        f << "      \"energy\": " << r.optimal_E << ",\n";
        f << "      \"merit_factor\": " << r.merit << ",\n";
        f << "      \"certified_exact\": true,\n";
        f << "      \"skew_symmetric\": " << (is_skew_symmetric(r.optimal_s) ? "true" : "false") << ",\n";
        f << "      \"nodes_visited\": " << r.nodes_visited << ",\n";
        f << "      \"prune_ratio\": " << setprecision(8) << r.prune_ratio << setprecision(6) << ",\n";
        f << "      \"elapsed_sec\": " << r.elapsed_sec << ",\n";
        f << "      \"spins_pm\": \"" << spins_to_pm(r.optimal_s) << "\",\n";
        f << "      \"bitstring\": \"" << spins_to_bits(r.optimal_s) << "\",\n";
        f << "      \"autocorrelations\": [";
        for (int k = 1; k < r.N; ++k) {
            f << r.C[k] << (k + 1 < r.N ? ", " : "");
        }
        f << "]\n";
        f << "    }" << (i + 1 < exact_results.size() ? "," : "") << "\n";
    }
    f << "  ],\n";

    f << "  \"memetic_tabu\": [\n";
    for (size_t i = 0; i < mts_results.size(); ++i) {
        const auto& r = mts_results[i];
        f << "    {\n";
        f << "      \"N\": " << r.N << ",\n";
        f << "      \"energy\": " << r.best_E << ",\n";
        f << "      \"merit_factor\": " << r.merit << ",\n";
        f << "      \"certified_exact\": false,\n";
        f << "      \"open_frontier\": " << (r.N >= 72 ? "true" : "false") << ",\n";
        f << "      \"skew_symmetric\": " << (r.best_is_skew ? "true" : "false") << ",\n";
        f << "      \"best_skew_energy\": " << r.best_skew_E << ",\n";
        f << "      \"best_unconstrained_energy\": " << r.best_unconstrained_E << ",\n";
        f << "      \"total_evals\": " << r.total_evals << ",\n";
        f << "      \"elapsed_sec\": " << r.elapsed_sec << ",\n";
        f << "      \"spins_pm\": \"" << spins_to_pm(r.best_s) << "\",\n";
        f << "      \"bitstring\": \"" << spins_to_bits(r.best_s) << "\",\n";
        f << "      \"autocorrelations\": [";
        for (int k = 1; k < r.N; ++k) {
            f << r.C[k] << (k + 1 < r.N ? ", " : "");
        }
        f << "]\n";
        f << "    }" << (i + 1 < mts_results.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
}

// ----------------------------------------------------------------------------
// Main Driver
// ----------------------------------------------------------------------------
int main(int argc, char** argv) {
    double budget_scale = 1.0;
    for (int i = 1; i < argc; ++i) {
        if (string(argv[i]) == "--quick") {
            budget_scale = 0.2;
        } else if (string(argv[i]) == "--scale" && i + 1 < argc) {
            budget_scale = atof(argv[++i]);
        }
    }

    cout << "========================================================================\n";
    cout << "  LABS / Bernasconi Spin-Glass Solver (C++17 + OpenMP, "
         << omp_get_max_threads() << " threads)\n";
    cout << "========================================================================\n\n";

    // 1. Verify O(N) incremental updates against naive O(N^2)
    cout << "[Self-Test 1] Verifying O(N) incremental Delta-E & C_k updates...\n";
    auto inc_res = verify_incremental_updates();
    cout << "  Checked " << inc_res.total_checks
         << " random single-spin & skew-pair flips -> discrepancies = "
         << inc_res.discrepancies << "\n";
    if (inc_res.discrepancies != 0) {
        cerr << "FATAL: Incremental update verification failed!\n";
        return 1;
    }

    // 2. Engine 1: Exact Symmetry-Pruned Branch-and-Bound Prover
    cout << "\n[Engine 1] Exact Symmetry-Pruned Branch-and-Bound Prover (N = 10..27)\n";
    cout << "  Verifying against exhaustive 2^N brute force for N <= 19...\n\n";
    cout << left << setw(5) << "N"
         << setw(8) << "E*"
         << setw(10) << "F*"
         << setw(14) << "Nodes"
         << setw(12) << "Pruned%"
         << setw(10) << "Time(s)"
         << setw(12) << "BF-Check"
         << "Optimal Sequence\n";
    cout << string(96, '-') << "\n";

    vector<int> exact_Ns = {10, 11, 13, 15, 17, 19, 21, 23, 25, 27};
    vector<BnBResult> exact_results;
    int bf_passed = 0;
    int bf_max_N = 0;

    for (int N : exact_Ns) {
        ExactLabsProver prover(N);
        auto res = prover.solve();

        string bf_status = "-";
        if (N <= 19) {
            auto bf = solve_brute_force(N);
            if (bf.first != res.optimal_E) {
                cerr << "FATAL: B&B E*=" << res.optimal_E
                     << " != Brute-Force E*=" << bf.first << " for N=" << N << "!\n";
                return 1;
            }
            bf_status = "MATCH";
            ++bf_passed;
            bf_max_N = N;
        }

        cout << left << setw(5) << res.N
             << setw(8) << res.optimal_E
             << setw(10) << fixed << setprecision(4) << res.merit
             << setw(14) << res.nodes_visited
             << setw(12) << setprecision(4) << (res.prune_ratio * 100.0)
             << setw(10) << setprecision(4) << res.elapsed_sec
             << setw(12) << bf_status
             << spins_to_pm(res.optimal_s) << "\n";

        exact_results.push_back(std::move(res));
    }

    // 3. Engine 2: 4-Core OpenMP Memetic Steepest-Descent Tabu Search
    cout << "\n[Engine 2] 4-Core OpenMP Memetic Steepest-Descent Tabu Search (N = 31..81)\n\n";
    cout << left << setw(5) << "N"
         << setw(8) << "BestE"
         << setw(10) << "F"
         << setw(8) << "SkewE"
         << setw(8) << "UncE"
         << setw(8) << "Sym?"
         << setw(12) << "Evals(M)"
         << setw(10) << "Time(s)"
         << "Regime\n";
    cout << string(82, '-') << "\n";

    // Time budgets (skew_sec, uncon_sec) scaled by budget_scale
    struct TargetSpec {
        int N;
        double skew_sec;
        double uncon_sec;
    };
    vector<TargetSpec> mts_targets = {
        {31, 0.5, 1.0},
        {41, 1.0, 2.0},
        {51, 1.5, 3.0},
        {61, 2.5, 4.0},
        {67, 3.5, 4.5},
        {71, 4.5, 5.5},
        {75, 6.0, 6.0},
        {81, 8.0, 8.0}
    };

    vector<MtsResult> mts_results;
    for (const auto& t : mts_targets) {
        auto res = run_memetic_tabu_search(t.N, t.skew_sec * budget_scale, t.uncon_sec * budget_scale);
        cout << left << setw(5) << res.N
             << setw(8) << res.best_E
             << setw(10) << fixed << setprecision(4) << res.merit
             << setw(8) << res.best_skew_E
             << setw(8) << res.best_unconstrained_E
             << setw(8) << (res.best_is_skew ? "skew" : "uncon")
             << setw(12) << setprecision(2) << (static_cast<double>(res.total_evals) / 1e6)
             << setw(10) << setprecision(2) << res.elapsed_sec
             << (res.N >= 72 ? "OPEN FRONTIER (N>=72)" : "Benchmark (exact known)")
             << "\n" << flush;
        mts_results.push_back(std::move(res));
    }

    write_json_results("labs_results.json", inc_res, bf_max_N, bf_passed, exact_results, mts_results);
    cout << "\nVerified results written to labs_results.json.\n";
    return 0;
}
