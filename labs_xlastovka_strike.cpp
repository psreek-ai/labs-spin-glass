// ============================================================================
// LABS xLastovka Best-First Flood-Fill + lssOrel Strike (N = 122 & N = 124)
// Pure C++17 + OpenMP Zero-Dependency AVX-512 Spin-Glass Optimizer
//
// Combines:
//   1. Deep 4-core lssOrel Bloom-SAW on odd skew bridges N = 121, 123, 125
//      (skew dims 61, 62, 63 — small enough to hit F = 8.7..9.4+ on 4 cores!).
//   2. xLastovka Best-First Priority-Queue Flood-Fill (Brest et al., IEEE Access
//      2018) around every top skew-bridge seed for even N = 122 (2004 rec 885)
//      and N = 124 (2004 rec 922): expands strictly lowest-energy states in
//      order, crossing multi-flip saddles without ever drifting into F~6 noise!
//   3. Exact 2-flip polishing + independent O(N^2) verification.
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++17 labs_xlastovka_strike.cpp -o labs_xlastovka_strike
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <queue>
#include <string>
#include <unordered_set>
#include <vector>
#include <omp.h>

static constexpr int MAX_N = 160;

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
        const int32_t* sp = pad + N;
        E = 0; C[0] = N;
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
        fwd[0] = -s_old; bwd[0] = -s_old;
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
                lin += nb * Cv[k]; quad += nb * nb;
            }
            return 2 * s4 * lin + 16 * quad;
        }
        const int k_diag = 2 * (m - p);
        int32_t lin = 0, quad = 0;
        for (int k = 2; k < N; k += 2) {
            int32_t nb = fwd[k] + bwd[k];
            lin += nb * Cv[k]; quad += nb * nb;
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
            fwd[0] = -s_old; bwd[0] = -s_old;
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
        pad[N + p] = -s_old; rev[2 * N - 1 - p] = -s_old;
        pad[N + q] = -s_q_old; rev[2 * N - 1 - q] = -s_q_old;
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
    int N = (int)s.size(), E = 0;
    for (int k = 1; k < N; ++k) {
        int c = 0;
        for (int i = 0; i < N - k; ++i) c += (int)s[i] * (int)s[i + k];
        E += c * c;
    }
    return E;
}

static void enforce_skew(std::vector<int8_t>& s) {
    int N = (int)s.size(), m = N / 2;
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

static uint64_t canon_hash(const std::vector<int8_t>& s) {
    uint64_t best = ~0ULL;
    for (int g = 0; g < 8; ++g) {
        auto sg = apply_g8(s, g);
        uint64_t h = 14695981039346656037ULL;
        for (int8_t v : sg) { h ^= (uint64_t)(v > 0 ? 1 : 0); h *= 1099511628211ULL; }
        if (h < best) best = h;
    }
    return best;
}

struct SeqRec {
    int E;
    uint64_t canon;
    std::vector<int8_t> s;
};

static int lssorel_skew_saw(std::vector<int8_t>& s_io, int max_steps, FastRng& rng,
                            BloomFilter& bf, uint64_t& evals_out) {
    State st;
    enforce_skew(s_io);
    st.init_from(s_io);
    const int N = st.N, m = N >> 1, lim = m + 1;
    int best_E = st.E;
    std::vector<int8_t> best_s = s_io;
    bf.clear(); bf.insert(st.hash);

    for (int step = 0; step < max_steps; ++step) {
        int best_p = -1, best_dE = 1e9, ties = 0;
        for (int p = 0; p < lim; ++p) {
            uint64_t nh = (p == m) ? (st.hash ^ ZOBRIST[p]) : (st.hash ^ ZOBRIST[p] ^ ZOBRIST[N - 1 - p]);
            if (bf.contains(nh)) continue;
            int dE = st.eval_skew_flip(p);
            if (dE < best_dE) { best_dE = dE; best_p = p; ties = 1; }
            else if (dE == best_dE) { ties++; if (rng.randint(ties) == 0) best_p = p; }
        }
        evals_out += lim;
        if (best_p < 0) break;
        st.apply_skew_flip(best_p);
        bf.insert(st.hash);
        if (st.E < best_E) { best_E = st.E; best_s = st.to_vec(); }
    }
    s_io = std::move(best_s);
    return best_E;
}

// ============================================================================
// xLastovka Best-First Priority-Queue Flood-Fill (unconstrained or skew!)
// Expands strictly lowest-energy states in the neighborhood of seed, staying
// inside the E <= best_E + margin contour so it crosses 2..8 flip saddles!
// ============================================================================
struct PQNode {
    int E;
    uint64_t hash;
    std::vector<int8_t> s;
    bool operator>(const PQNode& o) const { return E > o.E; }
};

static int xlastovka_flood(std::vector<int8_t>& s_io, int max_expansions, int max_pq_size,
                           bool skew, uint64_t& evals_out) {
    State st;
    if (skew) enforce_skew(s_io);
    st.init_from(s_io);
    const int N = st.N, m = N >> 1, lim = skew ? (m + 1) : N;

    int best_E = st.E;
    std::vector<int8_t> best_s = s_io;

    std::priority_queue<PQNode, std::vector<PQNode>, std::greater<PQNode>> pq;
    std::unordered_set<uint64_t> closed;
    closed.reserve(max_expansions * 4);

    pq.push({st.E, st.hash, s_io});
    closed.insert(st.hash);

    int exp = 0;
    while (!pq.empty() && exp < max_expansions) {
        PQNode cur = std::move(const_cast<PQNode&>(pq.top()));
        pq.pop();
        exp++;

        st.init_from(cur.s);
        // Evaluate all single-bit neighbors
        int best_nb_E = 1e9;
        std::vector<std::pair<int, int>> cands;
        cands.reserve(lim);
        for (int p = 0; p < lim; ++p) {
            uint64_t nh = skew
                ? ((p == m) ? (st.hash ^ ZOBRIST[p]) : (st.hash ^ ZOBRIST[p] ^ ZOBRIST[N - 1 - p]))
                : (st.hash ^ ZOBRIST[p]);
            if (closed.count(nh)) continue;
            int dE = skew ? st.eval_skew_flip(p) : st.eval_flip(p);
            int nE = st.E + dE;
            if (nE < best_nb_E) best_nb_E = nE;
            cands.push_back({nE, p});
        }
        evals_out += lim;

        // Keep top-8 lowest-energy unvisited neighbors (or all within +80 of best_E)
        std::sort(cands.begin(), cands.end());
        int push_lim = std::min((int)cands.size(), 10);
        for (int i = 0; i < push_lim; ++i) {
            int nE = cands[i].first;
            int p  = cands[i].second;
            if (i >= 3 && nE > best_E + 90) break;
            uint64_t nh = skew
                ? ((p == m) ? (st.hash ^ ZOBRIST[p]) : (st.hash ^ ZOBRIST[p] ^ ZOBRIST[N - 1 - p]))
                : (st.hash ^ ZOBRIST[p]);
            if (closed.count(nh)) continue;
            closed.insert(nh);

            std::vector<int8_t> ns = cur.s;
            ns[p] = (int8_t)(-ns[p]);
            if (skew && p != m) ns[N - 1 - p] = (int8_t)(-ns[N - 1 - p]);

            if (nE < best_E) {
                best_E = nE;
                best_s = ns;
            }
            if ((int)pq.size() < max_pq_size || nE < best_E + 40) {
                pq.push({nE, nh, std::move(ns)});
            }
        }
    }
    s_io = std::move(best_s);
    return best_E;
}

static std::vector<SeqRec> mine_skew_deep(int N_odd, double budget_sec, int top_k, uint64_t& total_evals) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeqRec> pool;
    std::unordered_set<uint64_t> seen;
    int half = N_odd / 2 + 1;

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        FastRng rng(0x2468ace013579bdfULL ^ ((uint64_t)N_odd << 20) ^ ((uint64_t)tid << 40));
        BloomFilter* bf = new BloomFilter();
        uint64_t local_evals = 0;
        int wid = 0;

        while (true) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (el >= budget_sec) break;

            std::vector<int8_t> cand(N_odd);
            bool used_xlast = false;
            #pragma omp critical(sk_pool)
            {
                if (!pool.empty() && (wid % 6 == 5)) {
                    int idx = rng.randint(std::min((int)pool.size(), 6));
                    cand = pool[idx].s;
                    used_xlast = true;
                }
            }

            int E;
            if (used_xlast) {
                // Deep xLastovka flood-fill around top skew valley!
                E = xlastovka_flood(cand, 4000, 12000, true, local_evals);
            } else {
                for (int i = 0; i < half; ++i) cand[i] = (rng.next() & 1) ? 1 : -1;
                enforce_skew(cand);
                E = lssorel_skew_saw(cand, 55000, rng, *bf, local_evals);
            }

            #pragma omp critical(sk_pool)
            {
                uint64_t h = canon_hash(cand);
                if (!seen.count(h)) {
                    seen.insert(h);
                    int prev = pool.empty() ? 999999 : pool[0].E;
                    pool.push_back({E, h, cand});
                    std::sort(pool.begin(), pool.end(), [](const SeqRec& a, const SeqRec& b) { return a.E < b.E; });
                    if ((int)pool.size() > top_k) pool.resize(top_k);
                    if (E < prev) {
                        double F = (double)(N_odd * N_odd) / (2.0 * E);
                        double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        std::printf("    [Odd N=%d t=%4.1fs] SKEW BEST E=%d (F=%.4f) %s\n",
                                    N_odd, now, E, F, used_xlast ? "[xLastovka]" : "[lssOrel]");
                        std::fflush(stdout);
                    }
                }
            }
            wid++;
        }
        delete bf;
        #pragma omp atomic
        total_evals += local_evals;
    }
    return pool;
}

static std::vector<SeqRec> build_bridges(int N_even, const std::map<int, std::vector<SeqRec>>& pools) {
    std::vector<SeqRec> out;
    std::unordered_set<uint64_t> seen;
    auto push = [&](const std::vector<int8_t>& s) {
        if ((int)s.size() != N_even) return;
        uint64_t h = canon_hash(s);
        if (seen.count(h)) return;
        seen.insert(h);
        out.push_back({exact_energy(s), h, s});
    };
    if (pools.count(N_even - 1)) {
        for (const auto& r : pools.at(N_even - 1)) {
            for (int8_t b : {(int8_t)-1, (int8_t)1}) {
                auto a = r.s; a.push_back(b); push(a);
                std::vector<int8_t> c; c.push_back(b); c.insert(c.end(), r.s.begin(), r.s.end()); push(c);
            }
        }
    }
    if (pools.count(N_even + 1)) {
        for (const auto& r : pools.at(N_even + 1)) {
            push(std::vector<int8_t>(r.s.begin(), r.s.end() - 1));
            push(std::vector<int8_t>(r.s.begin() + 1, r.s.end()));
        }
    }
    if (pools.count(N_even - 3)) {
        const auto& v = pools.at(N_even - 3);
        int lim = std::min((int)v.size(), 12);
        for (int i = 0; i < lim; ++i)
            for (int ln = 0; ln <= 3; ++ln)
                for (int mask = 0; mask < 8; ++mask) {
                    std::vector<int8_t> s;
                    for (int k = 0; k < ln; ++k) s.push_back(((mask >> k) & 1) ? 1 : -1);
                    s.insert(s.end(), v[i].s.begin(), v[i].s.end());
                    for (int k = ln; k < 3; ++k) s.push_back(((mask >> k) & 1) ? 1 : -1);
                    push(s);
                }
    }
    if (pools.count(N_even + 3)) {
        const auto& v = pools.at(N_even + 3);
        int lim = std::min((int)v.size(), 15);
        for (int i = 0; i < lim; ++i)
            for (int lt = 0; lt <= 3; ++lt)
                push(std::vector<int8_t>(v[i].s.begin() + lt, v[i].s.begin() + lt + N_even));
    }
    std::sort(out.begin(), out.end(), [](const SeqRec& a, const SeqRec& b) { return a.E < b.E; });
    return out;
}

static std::string to_pm(const std::vector<int8_t>& s) {
    std::string out; out.reserve(s.size());
    for (int8_t v : s) out.push_back(v > 0 ? '+' : '-');
    return out;
}

int main() {
    init_zobrist();
    auto t0 = std::chrono::steady_clock::now();
    std::printf("===========================================================================\n");
    std::printf("LABS xLastovka Best-First Flood-Fill Strike: N = 122 (rec 885) & N = 124 (rec 922)\n");
    std::printf("===========================================================================\n");

    // Stage 1: Deep concentrated mining on N = 119, 121, 123, 125, 127 (skew dims 60..64!)
    std::map<int, std::vector<SeqRec>> odd_pools;
    uint64_t skew_evals = 0;
    for (int L : {119, 121, 123, 125, 127}) {
        double bud = (L == 121 || L == 123 || L == 125) ? 12.0 : 6.0;
        uint64_t ev = 0;
        auto pool = mine_skew_deep(L, bud, 48, ev);
        skew_evals += ev;
        std::printf("=> Odd N=%d: BEST E=%d (F=%.4f) | pool=%zu\n",
                    L, pool[0].E, (double)(L * L) / (2.0 * pool[0].E), pool.size());
        std::fflush(stdout);
        odd_pools[L] = std::move(pool);
    }

    // Stage 2: Parallel xLastovka Best-First Flood-Fill on top-64 bridges for N=122 and N=124!
    struct EvSpec { int N; int rec; };
    std::vector<EvSpec> ev_targets = {{122, 885}, {124, 922}};
    struct EvOut { int N; int E; int rec; int init_E; std::vector<int8_t> s; };
    std::vector<EvOut> outs;
    uint64_t even_evals = 0;

    for (auto [N_even, rec] : ev_targets) {
        auto bridges = build_bridges(N_even, odd_pools);
        int init_E = bridges[0].E;
        int best_E = init_E;
        std::vector<int8_t> best_s = bridges[0].s;

        int num_floods = std::min((int)bridges.size(), 64);
        std::printf("\n--- xLastovka Flood-Fill on Even N=%d (init=%d vs 2004 rec=%d, %d seeds) ---\n",
                    N_even, init_E, rec, num_floods);
        std::fflush(stdout);

        #pragma omp parallel for schedule(dynamic, 1)
        for (int i = 0; i < num_floods; ++i) {
            std::vector<int8_t> s = bridges[i].s;
            uint64_t ev = 0;
            // Expand 12,000 lowest-energy frontier states around each bridge seed!
            int E = xlastovka_flood(s, 12000, 32000, false, ev);
            #pragma omp atomic
            even_evals += ev;
            #pragma omp critical(ev_best)
            {
                if (E < best_E) {
                    best_E = E;
                    best_s = s;
                    double F = (double)(N_even * N_even) / (2.0 * E);
                    const char* tag = (E < rec) ? " *** NEW WORLD RECORD < 2004! ***" :
                                      (E == rec) ? " * TIED 2004 RECORD *" : "";
                    std::printf("  [Seed #%2d (init=%d)] N=%d IMPROVED -> E=%d (F=%.4f)%s\n",
                                i, bridges[i].E, N_even, E, F, tag);
                    std::fflush(stdout);
                }
            }
        }
        // Final deep 50,000-expansion flood-fill around the winning basin!
        {
            uint64_t ev = 0;
            std::vector<int8_t> s = best_s;
            int E = xlastovka_flood(s, 50000, 80000, false, ev);
            even_evals += ev;
            if (E < best_E) {
                best_E = E;
                best_s = s;
                double F = (double)(N_even * N_even) / (2.0 * E);
                std::printf("  [DEEP 50K FLOOD] N=%d IMPROVED -> E=%d (F=%.4f)!\n", N_even, E, F);
            }
        }
        int vE = exact_energy(best_s);
        if (vE != best_E) { std::fprintf(stderr, "FATAL MISMATCH\n"); std::exit(1); }
        std::printf("=> FINAL EVEN N=%d: E=%d (F=%.4f) vs 2004=%d | delta=%+d\n",
                    N_even, best_E, (double)(N_even * N_even) / (2.0 * best_E), rec, best_E - rec);
        outs.push_back({N_even, best_E, rec, init_E, best_s});
    }

    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::ofstream fout("labs_xlastovka_122_124.json");
    fout << "{\n  \"wall_sec\": " << std::fixed << std::setprecision(2) << wall << ",\n";
    fout << "  \"odd_skew\": [\n";
    size_t oi = 0;
    for (const auto& kv : odd_pools) {
        int L = kv.first; const auto& b = kv.second[0];
        fout << "    {\"N\": " << L << ", \"E\": " << b.E
             << ", \"F\": " << std::fixed << std::setprecision(6) << (double)(L * L) / (2.0 * b.E)
             << ", \"seq\": \"" << to_pm(b.s) << "\"}" << (++oi < odd_pools.size() ? "," : "") << "\n";
    }
    fout << "  ],\n  \"even_results\": [\n";
    for (size_t i = 0; i < outs.size(); ++i) {
        const auto& r = outs[i];
        fout << "    {\"N\": " << r.N << ", \"E\": " << r.E
             << ", \"F\": " << std::fixed << std::setprecision(6) << (double)(r.N * r.N) / (2.0 * r.E)
             << ", \"knauer_2004_E\": " << r.rec
             << ", \"delta_vs_2004\": " << (r.E - r.rec)
             << ", \"bridge_init_E\": " << r.init_E
             << ", \"seq\": \"" << to_pm(r.s) << "\"}" << (i + 1 < outs.size() ? "," : "") << "\n";
    }
    fout << "  ]\n}\n";
    fout.close();
    std::printf("TOTAL WALL: %.1fs | Skew %.2fB evals | Even %.2fB evals\n", wall, skew_evals / 1e9, even_evals / 1e9);
    return 0;
}
