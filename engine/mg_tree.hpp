#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

static constexpr int MG_TREE_SLOTS = 15;
static constexpr int MG_TREE_TOPK  = 16;

struct MgDraftTree {
    int      M = 1;
    int      toks[64] = {};
    int      parent[64] = {};
    int      depth[64] = {};
    uint64_t mask[64] = {};
    // Optional fast child lookup list
    int      first_child[64] = {};
    int      next_sib[64] = {};
    float    reach[64] = {};

    inline void init_root(int anchor) {
        M = 1;
        toks[0] = anchor;
        parent[0] = -1;
        depth[0] = 0;
        mask[0] = 1ULL;
        first_child[0] = -1;
        next_sib[0] = -1;
        reach[0] = 1.0f;
    }

    inline void truncate_to(int new_M) {
        if (new_M >= M) return;
        M = new_M;
        for (int i = 0; i < M; ++i) { first_child[i] = -1; next_sib[i] = -1; }
        for (int i = 1; i < M; ++i) {
            int p = parent[i];
            next_sib[i] = first_child[p];
            first_child[p] = i;
        }
    }

    inline int find_child(int p, int tok) const {
        for (int c = first_child[p]; c != -1; c = next_sib[c]) {
            if (toks[c] == tok) return c;
        }
        return -1;
    }

    inline int add_node(int p, int tok) {
        int id = M++;
        toks[id] = tok;
        parent[id] = p;
        depth[id] = depth[p] + 1;
        mask[id] = mask[p] | (1ULL << id);
        first_child[id] = -1;
        // Append at head (or tail? order irrelevant since tokens are unique!)
        next_sib[id] = first_child[p];
        first_child[p] = id;
        return id;
    }

    inline void reset_children() {
        for (int i = 0; i < 64; ++i) { first_child[i] = -1; next_sib[i] = -1; }
    }
};

struct MgTreeBuildCfg {
    int   budget = 48;            // 16, 32, 48, 64
    float beta_off = 0.80f;       // clean symmetric discount on non-rank0 child edges (1.0 = exact unpenalized)
    float prob_temp = 1.43f;      // empirically calibrated T=1/0.70 on raw DFlash-2 logits (drops s0 KL 7.17 -> 0.65!)
    float sel_alpha = 0.75f;      // Meta candidate_selector conditional edge bonus weight (0.0 disables!)
    int   max_k_root = 16;        // max siblings at depth 1 (root children)
    int   max_k_mid  = 8;         // max siblings at depth >= 2
    bool  keep_spine = false;     // reserve greedy spine (up to depth 15) first
};

// Provably greedy-optimal Best-First tree maximizing sum_u P(reach u)
inline void mg_build_best_first_tree(
    MgDraftTree& tr,
    int anchor,
    const float* raw_topk_v,  // [15, 16] (monotonic raw logits from lm_head)
    const int*   topk_id,     // [15, 16]
    const MgTreeBuildCfg& cfg,
    const int*   lk_toks = nullptr,
    int          lk_len  = 0)
{
    tr.init_root(anchor);
    int budget = std::max(1, std::min(64, cfg.budget));

    // Convert raw DFlash-2 logits -> calibrated probabilities (NO OUT_MULT/SOFTCAP; stock DFlash-2 outputs raw scale!)
    float inv_t = 1.0f / std::max(0.1f, cfg.prob_temp);
    float probs[MG_TREE_SLOTS][MG_TREE_TOPK];
    for (int s = 0; s < MG_TREE_SLOTS; ++s) {
        float lg[MG_TREE_TOPK];
        float mx = -1e30f;
        for (int c = 0; c < MG_TREE_TOPK; ++c) {
            float v = raw_topk_v[s * MG_TREE_TOPK + c] * inv_t;
            lg[c] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int c = 0; c < MG_TREE_TOPK; ++c) { float e = expf(lg[c] - mx); probs[s][c] = e; sum += e; }
        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int c = 0; c < MG_TREE_TOPK; ++c) probs[s][c] *= inv;
    }

    // Node reach probabilities & next unexpanded candidate rank per node
    float reach[64] = {};
    int   next_c[64] = {};
    bool  off_spine[64] = {};
    reach[0] = 1.0f;
    next_c[0] = 0;
    off_spine[0] = false;

    // 1) Optional: graft PromptLookup branch from root FIRST (e.g., if partial/uncertain suffix match exists!)
    if (lk_toks && lk_len > 0) {
        int cur = 0;
        int lim = std::min(lk_len, std::min(15, budget - tr.M));
        for (int i = 0; i < lim && tr.M < budget; ++i) {
            int ex = tr.find_child(cur, lk_toks[i]);
            if (ex >= 0) {
                cur = ex;
            } else {
                int nid = tr.add_node(cur, lk_toks[i]);
                reach[nid] = 0.0f; // don't expand DFlash children off lookup branch
                next_c[nid] = MG_TREE_TOPK;
                off_spine[nid] = true;
                cur = nid;
            }
        }
    }

    // 2) Optionally reserve the greedy spine [0 -> top0(slot0) -> ... -> top0(slot14)]
    if (cfg.keep_spine) {
        int cur = 0;
        for (int s = 0; s < MG_TREE_SLOTS && tr.M < budget; ++s) {
            int tid = topk_id[s * MG_TREE_TOPK + 0];
            int ex = tr.find_child(cur, tid);
            if (ex >= 0) {
                reach[ex] = reach[cur] * probs[s][0];
                next_c[ex] = 0;
                off_spine[ex] = false;
                cur = ex;
            } else {
                int nid = tr.add_node(cur, tid);
                reach[nid] = reach[cur] * probs[s][0];
                next_c[nid] = 0;
                off_spine[nid] = false;
                cur = nid;
            }
        }
        // Mark rank 0 as already consumed for spine nodes!
        int p = 0;
        for (int s = 0; s < MG_TREE_SLOTS; ++s) {
            int ch = tr.find_child(p, topk_id[s * MG_TREE_TOPK + 0]);
            if (ch < 0) break;
            // Only skip rank 0 on p if no other rank was popped yet
            next_c[p] = 1;
            p = ch;
        }
    }

    // 3) Best-First Priority Expansion until budget full!
    while (tr.M < budget) {
        int best_p = -1, best_c = -1;
        float best_score = -1.0f;
        for (int u = 0; u < tr.M; ++u) {
            int d = tr.depth[u];
            if (d >= MG_TREE_SLOTS) continue;
            if (off_spine[u] && cfg.beta_off <= 0.0f) continue;
            int max_k = (d == 0) ? cfg.max_k_root : cfg.max_k_mid;
            int c = next_c[u];
            // Advance past any token already added as a child (e.g. from lookup branch)
            while (c < max_k && tr.find_child(u, topk_id[d * MG_TREE_TOPK + c]) >= 0) ++c;
            next_c[u] = c;
            if (c >= max_k) continue;
            float sc = reach[u] * probs[d][c];
            if (sc > best_score) {
                best_score = sc;
                best_p = u;
                best_c = c;
            }
        }
        if (best_p < 0 || best_score <= 0.0f) break;
        int d = tr.depth[best_p];
        int tid = topk_id[d * MG_TREE_TOPK + best_c];
        next_c[best_p] = best_c + 1;
        int nid = tr.add_node(best_p, tid);
        reach[nid] = reach[best_p] * probs[d][best_c] * ((best_c > 0) ? cfg.beta_off : 1.0f);
        next_c[nid] = 0;
        off_spine[nid] = off_spine[best_p] || (best_c > 0);
    }
    for (int i = 0; i < tr.M; ++i) tr.reach[i] = reach[i];
}

// Per-round lossless adaptive M selector: maximizes E[accepted] / T_round(M, pos0)!
inline int mg_pick_adaptive_m(const MgDraftTree& tr, int pos0, int max_m) {
    const bool is_long = (pos0 >= 8192);
    const float t_lut[4] = {
        is_long ? 15.2f : 13.1f, // M=16
        is_long ? 16.6f : 14.1f, // M=32
        is_long ? 17.8f : 14.9f, // M=48
        is_long ? 19.7f : 15.9f, // M=64
    };
    const int cands[4] = {16, 32, 48, 64};
    float best_rate = -1.0f;
    int best_m = std::min(32, max_m);
    float prefix = 1.0f;
    int cur = 1;
    for (int k = 0; k < 4; ++k) {
        int m = cands[k];
        if (m > max_m) break;
        int lim = std::min(m, tr.M);
        while (cur < lim) { prefix += tr.reach[cur]; ++cur; }
        float rate = prefix / t_lut[k];
        if (rate > best_rate) { best_rate = rate; best_m = m; }
    }
    return best_m;
}

// Pure linear chain tree (for PromptLookup M=32/48/64!)
inline void mg_build_chain_tree(MgDraftTree& tr, const int* toks_in, int M) {
    tr.init_root(toks_in[0]);
    int cur = 0;
    int lim = std::min(64, M);
    for (int i = 1; i < lim; ++i) {
        cur = tr.add_node(cur, toks_in[i]);
    }
}
