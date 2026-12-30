// ============================================================================
// LABS Even-Frontier Record Breaker v2 (labs_record_breaker.cpp)
// Pure C++17 + OpenMP Zero-Dependency AVX-512 lssOrel Bloom-SAW + Skew-Bridge
//
// Key Algorithmic Upgrade (v2):
//   Replaces destructive random-kick Tabu with true lssOrel-style cycle-free
//   Self-Avoiding Walks (SAW) backed by an L2-resident 512 KB 3-hash Zobrist
//   Bloom filter (FPR < 0.03% over 100k steps), PLUS:
//   - Dual-Array Branchless AVX-512 forward+mirror O(N) delta-E kernel
//   - Exact even-lag-only O(N/2) skew-symmetric kernel for odd N = 2m+1
//   - Exact 2-flip local polishing whenever a walk discovers a deep basin
//   - Focused high-budget Skew-Bridge (N-1, N+1, N-3, N+3 -> unconstrained SAW)
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++17 labs_record_breaker.cpp -o labs_record_breaker
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>

static constexpr int MAX_N = 192;

struct FastRng {
    uint64_t s;
    explicit FastRng(uint64_t seed = 0x9e3779b97f4a7c15ULL) : s(seed ? seed : 1ULL) {}
    inline uint64_t next() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    inline int randint(int n) { return (int)(next() % (uint64_t)n); }
};

static uint64_t ZOBRIST[MAX_N];
static void init_zobrist() {
    FastRng rng(0x517cc1b727220a95ULL);
    for (int i = 0; i < MAX_N; ++i) ZOBRIST[i] = rng.next();
}

// 512 KB L2-resident 3-hash Bloom Filter (2^22 bits = 4,194,304 bits)
struct BloomFilter {
    static constexpr uint32_t BITS = 1u << 22;
    static constexpr uint32_t MASK = BITS - 1;
    uint64_t words[BITS >> 6];

    BloomFilter() { clear(); }
    void clear() { std::memset(words, 0, sizeof(words)); }

    inline bool contains(uint64_t h) const {
        uint32_t b1 = (uint32_t)(h) & MASK;
        uint32_t b2 = (uint32_t)(h >> 22) & MASK;
        uint32_t b3 = (uint32_t)((h >> 42) ^ (h * 0x9e3779b97f4a7c15ULL >> 42)) & MASK;
        return ((words[b1 >> 6] >> (b1 & 63)) & 1ULL) &&
               ((words[b2 >> 6] >> (b2 & 63)) & 1ULL) &&
               ((words[b3 >> 6] >> (b3 & 63)) & 1ULL);
    }
    inline void insert(uint64_t h) {
        uint32_t b1 = (uint32_t)(h) & MASK;
        uint32_t b2 = (uint32_t)(h >> 22) & MASK;
        uint32_t b3 = (uint32_t)((h >> 42) ^ (h * 0x9e3779b97f4a7c15ULL >> 42)) & MASK;
        words[b1 >> 6] |= (1ULL << (b1 & 63));
        words[b2 >> 6] |= (1ULL << (b2 & 63));
        words[b3 >> 6] |= (1ULL << (b3 & 63));
    }
};

struct alignas(64) State {
    int N;
    int E;
    uint64_t hash;
    alignas(64) int32_t pad[3 * MAX_N];
    alignas(64) int32_t rev[3 * MAX_N];
    alignas(64) int32_t C[MAX_N];

    void init_from(const std::vector<int8_t>& s) {
        N = (int)s.size();
        std::memset(pad, 0, sizeof(int32_t) * 3 * MAX_N);
        std::memset(rev, 0, sizeof(int32_t) * 3 * MAX_N);
        std::memset(C,   0, sizeof(int32_t) * MAX_N);
        hash = 0;
        for (int i = 0; i < N; ++i) {
            int32_t v = (int32_t)s[i];
            pad[N + i] = v;
            rev[2 * N - 1 - i] = v;
            if (v > 0) hash ^= ZOBRIST[i];
        }
        recompute();
    }

    void recompute() {
        const int32_t* sp = pad + N;
        E = 0;
        C[0] = N;
        for (int k = 1; k < N; ++k) {
            int32_t sum = 0;
            for (int i = 0; i < N - k; ++i) sum += sp[i] * sp[i + k];
            C[k] = sum;
            E += sum * sum;
        }
    }

    inline int eval_flip(int p) const {
        const int32_t* __restrict__ fwd = pad + N + p;
        const int32_t* __restrict__ bwd = rev + (2 * N - 1 - p);
        const int32_t* __restrict__ Cv  = C;
        const int32_t s2 = -2 * fwd[0];
        int32_t lin = 0, quad = 0;
        #pragma omp simd reduction(+:lin, quad)
        for (int k = 1; k < N; ++k) {
            int32_t nb = fwd[k] + bwd[k];
            lin  += nb * Cv[k];
            quad += nb * nb;
        }
        return 2 * s2 * lin + 4 * quad;
    }

    inline void apply_flip(int p) {
        int32_t* __restrict__ fwd = pad + N + p;
        int32_t* __restrict__ bwd = rev + (2 * N - 1 - p);
        int32_t* __restrict__ Cv  = C;
        const int32_t s_old = fwd[0];
        const int32_t s2 = -2 * s_old;
        fwd[0] = -s_old;
        bwd[0] = -s_old;
        hash ^= ZOBRIST[p];
        int32_t dE = 0;
        #pragma omp simd reduction(+:dE)
        for (int k = 1; k < N; ++k) {
            int32_t dC = s2 * (fwd[k] + bwd[k]);
            dE += dC * (2 * Cv[k] + dC);
            Cv[k] += dC;
        }
        E += dE;
    }

    inline int eval_skew_flip(int p) const {
        const int m = N >> 1;
        const int32_t* __restrict__ fwd = pad + N + p;
        const int32_t* __restrict__ bwd = rev + (2 * N - 1 - p);
        const int32_t* __restrict__ Cv  = C;
        const int32_t s4 = -4 * fwd[0];
        if (p == m) {
            int32_t lin = 0, quad = 0;
            for (int k = 2; k < N; k += 2) {
                int32_t nb = bwd[k];
                lin  += nb * Cv[k];
                quad += nb * nb;
            }
            return 2 * s4 * lin + 16 * quad;
        }
        const int k_diag = 2 * (m - p);
        int32_t lin = 0, quad = 0;
        for (int k = 2; k < N; k += 2) {
            int32_t nb = fwd[k] + bwd[k];
            lin  += nb * Cv[k];
            quad += nb * nb;
        }
        int32_t dC_raw  = s4 * (fwd[k_diag] + bwd[k_diag]);
        int32_t dC_true = s4 * bwd[k_diag];
        int32_t dE = 2 * s4 * lin + 16 * quad;
        dE -= dC_raw  * (2 * Cv[k_diag] + dC_raw);
        dE += dC_true * (2 * Cv[k_diag] + dC_true);
        return dE;
    }

    inline void apply_skew_flip(int p) {
        const int m = N >> 1;
        const int q = N - 1 - p;
        int32_t* __restrict__ fwd = pad + N + p;
        int32_t* __restrict__ bwd = rev + (2 * N - 1 - p);
        int32_t* __restrict__ Cv  = C;
        const int32_t s_old = fwd[0];
        const int32_t s4 = -4 * s_old;
        if (p == m) {
            fwd[0] = -s_old;
            bwd[0] = -s_old;
            hash ^= ZOBRIST[p];
            int32_t dE = 0;
            for (int k = 2; k < N; k += 2) {
                int32_t dC = s4 * bwd[k];
                dE += dC * (2 * Cv[k] + dC);
                Cv[k] += dC;
            }
            E += dE;
            return;
        }
        const int k_diag = 2 * (m - p);
        const int32_t s_q_old = pad[N + q];
        int32_t dE = 0;
        for (int k = 2; k < N; k += 2) {
            int32_t nb = (k == k_diag) ? bwd[k] : (fwd[k] + bwd[k]);
            int32_t dC = s4 * nb;
            dE += dC * (2 * Cv[k] + dC);
            Cv[k] += dC;
        }
        pad[N + p] = -s_old;
        rev[2 * N - 1 - p] = -s_old;
        pad[N + q] = -s_q_old;
        rev[2 * N - 1 - q] = -s_q_old;
        hash ^= ZOBRIST[p] ^ ZOBRIST[q];
        E += dE;
    }

    std::vector<int8_t> to_vec() const {
        std::vector<int8_t> out(N);
        for (int i = 0; i < N; ++i) out[i] = (int8_t)pad[N + i];
        return out;
    }
};

static int exact_energy(const std::vector<int8_t>& s) {
    int N = (int)s.size();
    int E = 0;
    for (int k = 1; k < N; ++k) {
        int c = 0;
        for (int i = 0; i < N - k; ++i) c += (int)s[i] * (int)s[i + k];
        E += c * c;
    }
    return E;
}

static void enforce_skew(std::vector<int8_t>& s) {
    int N = (int)s.size();
    int m = N / 2;
    for (int j = 1; j <= m; ++j)
        s[m + j] = (int8_t)(((j & 1) ? -1 : 1) * (int)s[m - j]);
}

static std::vector<int8_t> apply_g8(const std::vector<int8_t>& a, int g) {
    int N = (int)a.size();
    std::vector<int8_t> b(N);
    for (int i = 0; i < N; ++i) {
        int src = (g & 2) ? (N - 1 - i) : i;
        int8_t v = a[src];
        if (g & 1) v = (int8_t)(-v);
        if ((g & 4) && (i & 1)) v = (int8_t)(-v);
        b[i] = v;
    }
    return b;
}

static uint64_t canonical_g8_hash(const std::vector<int8_t>& s) {
    uint64_t best = ~0ULL;
    for (int g = 0; g < 8; ++g) {
        auto sg = apply_g8(s, g);
        uint64_t h = 14695981039346656037ULL;
        for (int8_t v : sg) {
            h ^= (uint64_t)(v > 0 ? 1 : 0);
            h *= 1099511628211ULL;
        }
        if (h < best) best = h;
    }
    return best;
}

// Exact 2-flip descent polish (checks all pairs when trapped in a 1-flip optimum!)
static int polish_2flip(std::vector<int8_t>& s_io, bool skew, uint64_t& evals_out) {
    State st;
    if (skew) enforce_skew(s_io);
    st.init_from(s_io);
    const int lim = skew ? (st.N / 2 + 1) : st.N;
    bool improved = true;
    while (improved) {
        improved = false;
        // 1-flip descent first
        while (true) {
            int bp = -1, bdE = 0;
            for (int p = 0; p < lim; ++p) {
                int dE = skew ? st.eval_skew_flip(p) : st.eval_flip(p);
                if (dE < bdE) { bdE = dE; bp = p; }
            }
            evals_out += lim;
            if (bp < 0) break;
            if (skew) st.apply_skew_flip(bp); else st.apply_flip(bp);
            improved = true;
        }
        // 2-flip scan
        int best_i = -1, best_j = -1, best_dE = 0;
        for (int i = 0; i < lim; ++i) {
            int dEi = skew ? st.eval_skew_flip(i) : st.eval_flip(i);
            if (skew) st.apply_skew_flip(i); else st.apply_flip(i);
            for (int j = i + 1; j < lim; ++j) {
                int dEj = skew ? st.eval_skew_flip(j) : st.eval_flip(j);
                if (dEi + dEj < best_dE) {
                    best_dE = dEi + dEj; best_i = i; best_j = j;
                }
            }
            evals_out += (lim - 1 - i);
            if (skew) st.apply_skew_flip(i); else st.apply_flip(i); // undo
        }
        if (best_i >= 0) {
            if (skew) { st.apply_skew_flip(best_i); st.apply_skew_flip(best_j); }
            else      { st.apply_flip(best_i);      st.apply_flip(best_j); }
            improved = true;
        }
    }
    s_io = st.to_vec();
    return st.E;
}

// Pure lssOrel NO-KICK Self-Avoiding Walk (climbs gently over lowest saddles!)
static int lssorel_saw(std::vector<int8_t>& s_io, int max_steps, bool skew,
                       FastRng& rng, BloomFilter& bf, uint64_t& evals_out) {
    State st;
    if (skew) enforce_skew(s_io);
    st.init_from(s_io);
    const int N = st.N;
    const int m = N >> 1;
    const int lim = skew ? (m + 1) : N;
    int best_E = st.E;
    std::vector<int8_t> best_s = s_io;

    bf.clear();
    bf.insert(st.hash);

    for (int step = 0; step < max_steps; ++step) {
        int best_p = -1;
        int best_dE = 1e9;
        int ties = 0;

        for (int p = 0; p < lim; ++p) {
            uint64_t nh = skew
                ? ((p == m) ? (st.hash ^ ZOBRIST[p]) : (st.hash ^ ZOBRIST[p] ^ ZOBRIST[N - 1 - p]))
                : (st.hash ^ ZOBRIST[p]);
            if (bf.contains(nh)) continue; // strict self-avoiding!
            int dE = skew ? st.eval_skew_flip(p) : st.eval_flip(p);
            if (dE < best_dE) {
                best_dE = dE; best_p = p; ties = 1;
            } else if (dE == best_dE) {
                ties++;
                if (rng.randint(ties) == 0) best_p = p;
            }
        }
        evals_out += (uint64_t)lim;
        if (best_p < 0) break; // completely trapped -> end this SAW cleanly

        if (skew) st.apply_skew_flip(best_p); else st.apply_flip(best_p);
        bf.insert(st.hash);

        if (st.E < best_E) {
            best_E = st.E;
            best_s = st.to_vec();
        }
    }
    s_io = std::move(best_s);
    return best_E;
}

struct SeqRec {
    int E;
    uint64_t canon;
    std::vector<int8_t> s;
};

static std::vector<SeqRec> mine_skew_lssorel(int N_odd, double budget_sec, int top_k, uint64_t& total_evals) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeqRec> pool;
    std::unordered_set<uint64_t> seen;
    int half = N_odd / 2 + 1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        FastRng rng(0x13579bdf2468ace0ULL ^ ((uint64_t)N_odd << 21) ^ ((uint64_t)tid << 43));
        BloomFilter* bf = new BloomFilter();
        uint64_t local_evals = 0;
        int walk_id = 0;

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= budget_sec) break;

            std::vector<int8_t> cand(N_odd);
            bool from_elite = false;
            #pragma omp critical(sk_pool)
            {
                if (pool.size() >= 4 && (walk_id % 4 == 3)) {
                    int idx = rng.randint(std::min((int)pool.size(), 10));
                    cand = pool[idx].s;
                    // Medium perturbation (8..16 skew bits) to jump into neighboring funnel
                    int kicks = 6 + rng.randint(10);
                    for (int k = 0; k < kicks; ++k) {
                        int p = rng.randint(half);
                        cand[p] = (int8_t)(-cand[p]);
                    }
                    enforce_skew(cand);
                    from_elite = true;
                }
            }
            if (!from_elite) {
                for (int i = 0; i < half; ++i) cand[i] = (rng.next() & 1) ? 1 : -1;
                enforce_skew(cand);
            }

            // Long pure NO-KICK SAW (45,000 steps!)
            int steps = 45000;
            int E = lssorel_saw(cand, steps, true, rng, *bf, local_evals);

            // If promising, run exact 2-flip polish!
            bool worth_polish = false;
            #pragma omp critical(sk_pool)
            {
                worth_polish = (pool.size() < (size_t)top_k || E <= pool.back().E + 30);
            }
            if (worth_polish) {
                E = polish_2flip(cand, true, local_evals);
                #pragma omp critical(sk_pool)
                {
                    uint64_t h = canonical_g8_hash(cand);
                    if (!seen.count(h)) {
                        seen.insert(h);
                        int prev_best = pool.empty() ? 999999 : pool[0].E;
                        pool.push_back({E, h, cand});
                        std::sort(pool.begin(), pool.end(), [](const SeqRec& a, const SeqRec& b) { return a.E < b.E; });
                        if ((int)pool.size() > top_k) pool.resize(top_k);
                        if (E < prev_best) {
                            double F = (double)(N_odd * N_odd) / (2.0 * E);
                            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                            std::printf("    [Odd N=%d t=%4.1fs] NEW SKEW BEST E=%d (F=%.4f)\n", N_odd, el, E, F);
                            std::fflush(stdout);
                        }
                    }
                }
            }
            walk_id++;
        }
        delete bf;
        #pragma omp atomic
        total_evals += local_evals;
    }
    return pool;
}

static std::vector<SeqRec> build_bridges(int N_even, const std::map<int, std::vector<SeqRec>>& odd_pools) {
    std::vector<SeqRec> cands;
    std::unordered_set<uint64_t> seen;
    auto push = [&](const std::vector<int8_t>& s) {
        if ((int)s.size() != N_even) return;
        uint64_t h = canonical_g8_hash(s);
        if (seen.count(h)) return;
        seen.insert(h);
        cands.push_back({exact_energy(s), h, s});
    };
    if (odd_pools.count(N_even - 1)) {
        for (const auto& r : odd_pools.at(N_even - 1)) {
            for (int8_t b : {(int8_t)-1, (int8_t)1}) {
                auto a = r.s; a.push_back(b); push(a);
                std::vector<int8_t> c; c.reserve(N_even); c.push_back(b);
                c.insert(c.end(), r.s.begin(), r.s.end()); push(c);
            }
        }
    }
    if (odd_pools.count(N_even + 1)) {
        for (const auto& r : odd_pools.at(N_even + 1)) {
            push(std::vector<int8_t>(r.s.begin(), r.s.end() - 1));
            push(std::vector<int8_t>(r.s.begin() + 1, r.s.end()));
        }
    }
    if (odd_pools.count(N_even - 3)) {
        const auto& v = odd_pools.at(N_even - 3);
        int lim = std::min((int)v.size(), 10);
        for (int i = 0; i < lim; ++i) {
            for (int ln = 0; ln <= 3; ++ln) {
                for (int mask = 0; mask < 8; ++mask) {
                    std::vector<int8_t> s; s.reserve(N_even);
                    for (int k = 0; k < ln; ++k) s.push_back(((mask >> k) & 1) ? 1 : -1);
                    s.insert(s.end(), v[i].s.begin(), v[i].s.end());
                    for (int k = ln; k < 3; ++k) s.push_back(((mask >> k) & 1) ? 1 : -1);
                    push(s);
                }
            }
        }
    }
    if (odd_pools.count(N_even + 3)) {
        const auto& v = odd_pools.at(N_even + 3);
        int lim = std::min((int)v.size(), 15);
        for (int i = 0; i < lim; ++i) {
            for (int lt = 0; lt <= 3; ++lt) {
                push(std::vector<int8_t>(v[i].s.begin() + lt, v[i].s.begin() + lt + N_even));
            }
        }
    }
    std::sort(cands.begin(), cands.end(), [](const SeqRec& a, const SeqRec& b) { return a.E < b.E; });
    return cands;
}

struct TargetResult {
    int N;
    int best_E;
    int knauer_2004_E;
    int bridge_init_E;
    double best_F;
    double knauer_F;
    double wall_sec;
    uint64_t evals;
    std::vector<int8_t> best_s;
};

static TargetResult attack_even_lssorel(int N_even, int knauer_E, double budget_sec,
                                        const std::map<int, std::vector<SeqRec>>& odd_pools) {
    auto t0 = std::chrono::steady_clock::now();
    auto bridges = build_bridges(N_even, odd_pools);
    int bridge_init = bridges.empty() ? 999999 : bridges[0].E;
    int global_best_E = bridge_init;
    std::vector<int8_t> global_best_s = bridges[0].s;

    std::printf("  [Even N=%d] Top bridge init E=%d (F=%.4f) vs 2004 rec E=%d (F=%.4f) | %zu seeds | %.1fs lssOrel SAW...\n",
                N_even, bridge_init, (double)(N_even * N_even) / (2.0 * bridge_init),
                knauer_E, (double)(N_even * N_even) / (2.0 * knauer_E), bridges.size(), budget_sec);
    std::fflush(stdout);

    uint64_t total_evals = 0;
    int next_bidx = 0;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        FastRng rng(0xfedcba9876543210ULL ^ ((uint64_t)N_even << 19) ^ ((uint64_t)tid << 41));
        BloomFilter* bf = new BloomFilter();
        uint64_t local_evals = 0;

        while (true) {
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (elapsed >= budget_sec) break;

            std::vector<int8_t> start_s;
            #pragma omp critical(ev_lock)
            {
                if (next_bidx < std::min((int)bridges.size(), 80)) {
                    start_s = bridges[next_bidx++].s;
                } else if (rng.randint(3) < 2) {
                    // Start from current best or top bridge with small-to-medium perturbation
                    int bpick = rng.randint(std::min((int)bridges.size(), 20));
                    start_s = (rng.randint(2) == 0) ? global_best_s : bridges[bpick].s;
                    int kicks = 2 + rng.randint(8);
                    for (int k = 0; k < kicks; ++k) {
                        int idx = rng.randint(N_even);
                        start_s[idx] = (int8_t)(-start_s[idx]);
                    }
                } else {
                    start_s.resize(N_even);
                    for (int i = 0; i < N_even; ++i) start_s[i] = (rng.next() & 1) ? 1 : -1;
                }
            }

            // Long pure NO-KICK unconstrained SAW (35,000 steps!)
            int E = lssorel_saw(start_s, 35000, false, rng, *bf, local_evals);

            bool try_polish = false;
            #pragma omp critical(ev_lock)
            {
                try_polish = (E <= global_best_E + 20);
            }
            if (try_polish) {
                E = polish_2flip(start_s, false, local_evals);
                #pragma omp critical(ev_lock)
                {
                    if (E < global_best_E) {
                        global_best_E = E;
                        global_best_s = start_s;
                        double F = (double)(N_even * N_even) / (2.0 * E);
                        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        const char* tag = (E < knauer_E) ? " *** NEW WORLD RECORD < 2004! ***" :
                                          (E == knauer_E) ? " * TIED 2004 RECORD *" : "";
                        std::printf("    [Even N=%d t=%5.1fs] IMPROVED -> E=%d (F=%.4f)%s\n",
                                    N_even, el, E, F, tag);
                        std::fflush(stdout);
                    }
                }
            }
        }
        delete bf;
        #pragma omp atomic
        total_evals += local_evals;
    }

    int verified_E = exact_energy(global_best_s);
    if (verified_E != global_best_E) {
        std::fprintf(stderr, "FATAL VERIFICATION MISMATCH N=%d\n", N_even);
        std::exit(1);
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return {
        N_even, verified_E, knauer_E, bridge_init,
        (double)(N_even * N_even) / (2.0 * verified_E),
        (double)(N_even * N_even) / (2.0 * knauer_E),
        wall, total_evals, std::move(global_best_s)
    };
}

static std::string to_pm(const std::vector<int8_t>& s) {
    std::string out; out.reserve(s.size());
    for (int8_t v : s) out.push_back(v > 0 ? '+' : '-');
    return out;
}

int main(int argc, char** argv) {
    init_zobrist();
    double scale = (argc >= 2) ? std::atof(argv[1]) : 1.0;
    if (scale <= 0.05) scale = 1.0;

    std::printf("===========================================================================\n");
    std::printf("LABS v2 Pure lssOrel Bloom-SAW Record Breaker | Threads=%d | scale=%.2f\n",
                omp_get_max_threads(), scale);
    std::printf("===========================================================================\n");
    auto t0 = std::chrono::steady_clock::now();

    // Focused strike on the 4 prime weak 2004 even records:
    // N=124 (rec 922, F=8.338), N=140 (rec 1178, F=8.319),
    // N=142 (rec 1235, F=8.164 - #1 weakest!), N=144 (rec 1248, F=8.308)
    // Plus N=152 (rec 1388), N=154 (rec 1429)
    struct TSpec { int N; int rec; double bud; };
    std::vector<TSpec> targets = {
        {124,  922, 18.0 * scale},
        {140, 1178, 22.0 * scale},
        {142, 1235, 30.0 * scale},
        {144, 1248, 22.0 * scale},
        {152, 1388, 22.0 * scale},
        {154, 1429, 25.0 * scale},
    };

    // High-value odd skew bridge lengths (concentrated budget per odd length!)
    std::vector<int> odd_lengths = {121, 123, 125, 139, 141, 143, 145, 149, 151, 153, 155};
    std::map<int, std::vector<SeqRec>> odd_pools;
    uint64_t skew_evals = 0;

    std::printf("\n--- STAGE 1: Deep Pure lssOrel Bloom-SAW on 11 Odd Skew Bridges ---\n");
    for (int L : odd_lengths) {
        double bud = (L == 141 || L == 143 || L == 123 || L == 125) ? (12.0 * scale) : (8.0 * scale);
        uint64_t ev = 0;
        auto pool = mine_skew_lssorel(L, bud, 36, ev);
        skew_evals += ev;
        double F = (double)(L * L) / (2.0 * pool[0].E);
        std::printf("=> Odd N=%3d: BEST E=%4d (F=%.4f) | %.1fM skew-evals/s\n",
                    L, pool[0].E, F, (double)ev / (bud * 1e6));
        std::fflush(stdout);
        odd_pools[L] = std::move(pool);
    }

    std::printf("\n--- STAGE 2: Unconstrained lssOrel Bloom-SAW + 2-Flip Polish on Even N ---\n");
    std::vector<TargetResult> results;
    uint64_t even_evals = 0;
    for (const auto& t : targets) {
        auto r = attack_even_lssorel(t.N, t.rec, t.bud, odd_pools);
        even_evals += r.evals;
        std::printf("=> EVEN N=%3d: E=%4d (F=%.4f) vs 2004=%4d (F=%.4f) | delta=%+4d | %.1fM evals/s\n",
                    r.N, r.best_E, r.best_F, r.knauer_2004_E, r.knauer_F,
                    r.best_E - r.knauer_2004_E, (double)r.evals / (r.wall_sec * 1e6));
        std::fflush(stdout);
        results.push_back(std::move(r));
    }

    double total_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    std::ofstream fout("labs_even_124_154_results.json");
    fout << "{\n";
    fout << "  \"engine\": \"labs_record_breaker.cpp v2 (AVX-512 Pure lssOrel 512KB Bloom-SAW + 2-Flip Polish + Skew-Bridge)\",\n";
    fout << "  \"total_wall_sec\": " << std::fixed << std::setprecision(2) << total_wall << ",\n";
    fout << "  \"skew_evals\": " << skew_evals << ",\n";
    fout << "  \"even_evals\": " << even_evals << ",\n";
    fout << "  \"odd_bridge_best\": [\n";
    size_t oi = 0;
    for (const auto& kv : odd_pools) {
        int L = kv.first;
        const auto& b = kv.second[0];
        fout << "    {\"N\": " << L << ", \"E\": " << b.E
             << ", \"F\": " << std::fixed << std::setprecision(6) << (double)(L * L) / (2.0 * b.E)
             << ", \"skew\": true, \"seq\": \"" << to_pm(b.s) << "\"}"
             << (++oi < odd_pools.size() ? "," : "") << "\n";
    }
    fout << "  ],\n";
    fout << "  \"even_targets\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        fout << "    {\"N\": " << r.N
             << ", \"E\": " << r.best_E
             << ", \"F\": " << std::fixed << std::setprecision(6) << r.best_F
             << ", \"knauer_2004_E\": " << r.knauer_2004_E
             << ", \"knauer_2004_F\": " << std::fixed << std::setprecision(6) << r.knauer_F
             << ", \"delta_vs_2004\": " << (r.best_E - r.knauer_2004_E)
             << ", \"bridge_init_E\": " << r.bridge_init_E
             << ", \"wall_sec\": " << std::fixed << std::setprecision(2) << r.wall_sec
             << ", \"evals\": " << r.evals
             << ", \"seq\": \"" << to_pm(r.best_s) << "\"}"
             << (i + 1 < results.size() ? "," : "") << "\n";
    }
    fout << "  ]\n";
    fout << "}\n";
    fout.close();

    std::printf("\n===========================================================================\n");
    std::printf("SUMMARY v2 (Total %.1fs | Skew %.2fB evals | Even %.2fB evals):\n",
                total_wall, skew_evals / 1e9, even_evals / 1e9);
    for (const auto& r : results) {
        const char* st = (r.best_E < r.knauer_2004_E) ? "*** NEW RECORD < 2004! ***" :
                         (r.best_E == r.knauer_2004_E) ? "* TIED 2004 *" : "behind";
        std::printf("  N=%3d | E=%4d (F=%.4f) | 2004=%4d (F=%.4f) | delta=%+4d | %s\n",
                    r.N, r.best_E, r.best_F, r.knauer_2004_E, r.knauer_F,
                    r.best_E - r.knauer_2004_E, st);
    }
    std::printf("===========================================================================\n");
    return 0;
}
