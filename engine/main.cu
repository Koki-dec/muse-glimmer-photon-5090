#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#endif

#include "mg_engine.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// Extract exact row-wise Top-64 candidates (actually 64 tiles x top-16 -> CPU picks exact Top-64)
//Wait: for guaranteed exact Top-64 even if clustered, run 1-pass per-warp top-16 across 4 tiles -> 202048/256=789 floats/thread!
// Even simpler & 100% exact: call df_mg_topk16_s1_kernel with DF_MG_TOPK_TILES=64 (1024 cands/row, 0.01ms D2H) —
// OR keep top-64 directly per row with a 1-block 256-thread insertion/bitonic scan!
// For M=16/32, 16x64x16 = 16384 uint64s = 128 KB (virtually exact; for >16 in same 3157-elem bucket, extremely rare).
// Here we also compute softcap on the exact top candidates on CPU.

struct SampleCfg {
    float temperature = 0.0f;
    float top_p = 0.95f;
    int   top_k = 64;
    uint32_t seed = 0;
};

struct Cand { float v; int id; };

static void get_row_top_cands(MgEngine& eng, int M, int V, std::vector<unsigned long long>& h_tile_ws, unsigned long long* d_tile_ws) {
    df_mg_topk16_s1_kernel<<<dim3(DF_MG_TOPK_TILES, M), 256, 0, eng.stream>>>(eng.ws_logits, V, d_tile_ws);
    h_tile_ws.resize((size_t)M * DF_MG_TOPK_TILES * 16);
    CUDA_CHECK(cudaMemcpyAsync(h_tile_ws.data(), d_tile_ws, h_tile_ws.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost, eng.stream));
    CUDA_CHECK(cudaStreamSynchronize(eng.stream));
}

static inline float unpack_val_h(unsigned long long k) {
    uint32_t ord = (uint32_t)(k >> 32);
    uint32_t bits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
    float f; memcpy(&f, &bits, 4); return f;
}
static inline int unpack_id_h(unsigned long long k) {
    return (int)(0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFu));
}

static void build_target_probs(const unsigned long long* row_ws, const SampleCfg& cfg, std::vector<Cand>& out_probs) {
    static Cand buf[DF_MG_TOPK_TILES * 16];
    const int n_all = DF_MG_TOPK_TILES * 16;
    for (int i = 0; i < n_all; ++i) {
        buf[i].v = unpack_val_h(row_ws[i]);
        buf[i].id = unpack_id_h(row_ws[i]);
    }
    int K = std::max(1, std::min(cfg.top_k > 0 ? cfg.top_k : 64, n_all));
    std::partial_sort(buf, buf + K, buf + n_all, [](const Cand& a, const Cand& b) {
        return a.v > b.v || (a.v == b.v && a.id < b.id);
    });
    const float sc = MG_OUT_MULT / MG_SOFTCAP;
    const float inv_t = 1.0f / std::max(1e-5f, cfg.temperature);
    float mx = -1e30f;
    for (int i = 0; i < K; ++i) {
        buf[i].v = (MG_SOFTCAP * tanhf(buf[i].v * sc)) * inv_t;
        if (buf[i].v > mx) mx = buf[i].v;
    }
    float sum = 0.0f;
    for (int i = 0; i < K; ++i) { buf[i].v = expf(buf[i].v - mx); sum += buf[i].v; }
    for (int i = 0; i < K; ++i) buf[i].v /= sum;
    int keep = K;
    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        float cum = 0.0f;
        for (int i = 0; i < K; ++i) { cum += buf[i].v; if (cum >= cfg.top_p) { keep = i + 1; break; } }
    }
    float renorm = 0.0f;
    for (int i = 0; i < keep; ++i) renorm += buf[i].v;
    out_probs.resize(keep);
    for (int i = 0; i < keep; ++i) out_probs[i] = { buf[i].v / renorm, buf[i].id };
}

static int sample_from_probs(const std::vector<Cand>& probs, int exclude_id, std::mt19937& rng) {
    float tot = 0.0f;
    for (const auto& c : probs) if (c.id != exclude_id) tot += c.v;
    if (tot <= 0.0f) return probs[0].id;
    std::uniform_real_distribution<float> dist(0.0f, tot);
    float r = dist(rng), acc = 0.0f;
    for (const auto& c : probs) {
        if (c.id == exclude_id) continue;
        acc += c.v;
        if (acc >= r) return c.id;
    }
    for (int i = (int)probs.size() - 1; i >= 0; --i) if (probs[i].id != exclude_id) return probs[i].id;
    return probs[0].id;
}

static std::vector<int> parse_ids(const char* s) {
    std::vector<int> out;
    const char* p = s;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (!*p) break;
        out.push_back(std::atoi(p));
        while (*p && *p != ',' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
    }
    return out;
}

static std::string percent_decode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int hi = hex_val(s[i + 1]), lo = hex_val(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back((char)((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

static bool load_floats_file(const std::string& path, std::vector<float>& out) {
    FILE* fp = win_fopen_rb(path);
    if (!fp) return false;
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    if (sz <= 0 || (sz % 4) != 0) { fclose(fp); return false; }
    out.resize(sz / 4);
    size_t got = fread(out.data(), 4, out.size(), fp);
    fclose(fp);
    return got == out.size();
}

struct ImgSpec {
    std::string path;
    int gh = 0, gw = 0;
};

struct RunStats {
    int emitted = 0, rounds = 0, df_rounds = 0, lk_rounds = 0;
    int df_acc = 0, df_prop = 0, lk_acc = 0, lk_prop = 0;
    int reused = 0;
    double prefill_ms = 0.0, gen_ms = 0.0, draft_ms = 0.0, verify_ms = 0.0, ingest_ms = 0.0, vis_ms = 0.0;
};

struct GenSession {
    MgEngine& eng;
    std::vector<int> kv_tokens;
    bool kv_had_img = false;
    unsigned long long* d_topk_ws = nullptr;
    int* d_img_cursor = nullptr;
    std::vector<unsigned long long> h_topk_ws;
    std::mt19937 rng;

    GenSession(MgEngine& e) : eng(e), rng(1234567) {
        CUDA_CHECK(cudaMalloc(&d_topk_ws, (size_t)64 * DF_MG_TOPK_TILES * 16 * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_img_cursor, sizeof(int)));
    }
    ~GenSession() {
        if (d_topk_ws) cudaFree(d_topk_ws);
        if (d_img_cursor) cudaFree(d_img_cursor);
    }

    template <typename EmitFn>
    RunStats generate(
        const std::vector<int>& prompt,
        const std::vector<ImgSpec>& imgs,
        int max_new,
        const std::vector<int>& eos_ids,
        const std::string& spec_mode,
        const SampleCfg& scfg,
        bool allow_reuse,
        std::vector<int>& gen_out,
        EmitFn on_token,
        const MgTreeBuildCfg& tree_cfg = {},
        int tree_m = 0,
        bool tree_adaptive = false)
    {
        RunStats st;
        gen_out.clear();
        if (prompt.empty() || (int)prompt.size() >= eng.max_ctx - 4) {
            fprintf(stderr, "[Gen] Prompt length %zu out of range (max_ctx=%d)\n", prompt.size(), eng.max_ctx);
            return st;
        }
        max_new = std::max(1, std::min(max_new, eng.max_ctx - (int)prompt.size() - 2));
        if (scfg.seed != 0) rng.seed(scfg.seed);
        auto is_eos = [&](int t) {
            for (int e : eos_ids) if (t == e) return true;
            return false;
        };

        // Optional Vision encoding (0.00 GB idle VRAM — allocated & freed inside encode_image!)
        float* d_img_embs = nullptr;
        int total_img_toks = 0;
        if (!imgs.empty()) {
            auto tv0 = std::chrono::high_resolution_clock::now();
            std::vector<int> counts;
            for (const auto& im : imgs) { total_img_toks += (im.gh * im.gw) / 4; counts.push_back((im.gh * im.gw) / 4); }
            CUDA_CHECK(cudaMalloc(&d_img_embs, (size_t)total_img_toks * MG_HIDDEN * sizeof(float)));
            int off_tok = 0;
            for (size_t i = 0; i < imgs.size(); ++i) {
                std::vector<float> hp;
                if (!load_floats_file(imgs[i].path, hp) || (int)hp.size() != imgs[i].gh * imgs[i].gw * 1176) {
                    fprintf(stderr, "[Vision] Failed to load %s (%dx%d)\n", imgs[i].path.c_str(), imgs[i].gh, imgs[i].gw);
                    cudaFree(d_img_embs);
                    return st;
                }
                if (!MgVisionEncoder::encode_image(eng.st, hp.data(), imgs[i].gh, imgs[i].gw, d_img_embs + (size_t)off_tok * MG_HIDDEN, eng.stream)) {
                    fprintf(stderr, "[Vision] encode_image failed\n");
                    cudaFree(d_img_embs);
                    return st;
                }
                off_tok += counts[i];
            }
            CUDA_CHECK(cudaMemsetAsync(d_img_cursor, 0, sizeof(int), eng.stream));
            st.vis_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tv0).count();
        }

        // Exact multi-turn KV prefix reuse (text-only follow-ups, safe SWA ring boundary!)
        int reuse = 0;
        if (allow_reuse && imgs.empty() && !kv_had_img && !kv_tokens.empty()) {
            int lim = (int)std::min(kv_tokens.size(), prompt.size());
            while (reuse < lim && kv_tokens[reuse] == prompt[reuse]) ++reuse;
            if (reuse >= (int)prompt.size()) reuse = (int)prompt.size() - 1;
            // Rolling back is only valid while the window [reuse-2048, reuse) is still intact in the SWA ring
            if (reuse > 0 && ((int)kv_tokens.size() - reuse) > (MG_SWA_RING - MG_SWA_WIN - 64)) reuse = 0;
            // Also require at least 1 token prefill when prompt changed
            if (reuse < 8) reuse = 0;
        }
        st.reused = reuse;

        auto tp0 = std::chrono::high_resolution_clock::now();
        int pos = reuse;
        int last_pred = 0;
        int h_out[64];
        const bool use_spec = (spec_mode != "none");
        std::vector<Cand> probs;

        const int ingest_start = std::max(reuse, (int)prompt.size() - DF_MG_RING_CAP);
        for (size_t off = (size_t)reuse; off < prompt.size(); ) {
            int rem = (int)(prompt.size() - off);
#ifdef MG_PHOTON_KV
            if (!d_img_embs && rem >= PF_SUB_CHUNK) {
                int pc = eng.pf_chunk_pref;
                int chunk = (rem >= pc) ? pc
                          : ((rem >= 2048) ? 2048 : ((rem >= 1280) ? 1280 : ((rem >= 1024) ? 1024 : PF_SUB_CHUNK)));
                bool is_last = (off + chunk == prompt.size());
                bool need_taps = use_spec && (pos + chunk > ingest_start);
                int ingest_from = std::max(0, ingest_start - pos);
                eng.run_prefill_lt(chunk, pos, prompt.data() + off, need_taps, ingest_from, is_last, h_out);
                if (is_last) {
                    if (scfg.temperature <= 0.0f) {
                        last_pred = h_out[0];
                    } else {
                        get_row_top_cands(eng, 1, MG_VOCAB, h_topk_ws, d_topk_ws);
                        build_target_probs(h_topk_ws.data(), scfg, probs);
                        last_pred = sample_from_probs(probs, -1, rng);
                    }
                }
                pos += chunk;
                off += chunk;
                continue;
            }
#endif
#ifdef MG_PHOTON_KV
            // One padded high-throughput pass for the whole tail instead of 32/16/1-token steps
            if (!d_img_embs && rem >= eng.pf_pad_min && rem != 16 && rem != 32) {
                int m_pad = (rem <= 128) ? 128 : ((rem <= 256) ? 256 : ((rem <= 384) ? 384 : 512));
                if (pos + m_pad <= eng.max_ctx) {
                    int padded[512];
                    for (int i = 0; i < m_pad; ++i) padded[i] = prompt[off + (size_t)(i % rem)];
                    bool need_taps = use_spec && (pos + rem > ingest_start);
                    eng.run_prefill_lt(m_pad, pos, padded, need_taps, std::max(0, ingest_start - pos), true, h_out, rem);
                    if (scfg.temperature <= 0.0f) {
                        last_pred = h_out[0];
                    } else {
                        get_row_top_cands(eng, 1, MG_VOCAB, h_topk_ws, d_topk_ws);
                        build_target_probs(h_topk_ws.data(), scfg, probs);
                        last_pred = sample_from_probs(probs, -1, rng);
                    }
                    pos += rem;
                    off += rem;
                    continue;
                }
            }
#endif
            int chunk = (rem >= 32) ? 32 : ((rem >= 16) ? 16 : 1);
            if (chunk > rem) chunk = rem;
            bool is_last = (off + chunk == prompt.size());
            bool need_taps = use_spec && (pos + chunk > ingest_start);
            if (d_img_embs) {
                eng.run_forward_vis(chunk, pos, prompt.data() + off, h_out, is_last, need_taps, d_img_embs, total_img_toks, d_img_cursor);
            } else {
                eng.run_forward(chunk, pos, prompt.data() + off, h_out, is_last, need_taps);
            }
            if (need_taps) {
                eng.df.ingest_context_taps(eng.ws_taps, chunk, eng.d_pos0, eng.stream);
            }
            if (is_last) {
                if (scfg.temperature <= 0.0f) {
                    last_pred = h_out[chunk - 1];
                } else {
                    get_row_top_cands(eng, chunk, MG_VOCAB, h_topk_ws, d_topk_ws);
                    build_target_probs(h_topk_ws.data() + (size_t)(chunk - 1) * DF_MG_TOPK_TILES * 16, scfg, probs);
                    last_pred = sample_from_probs(probs, -1, rng);
                }
            }
            pos += chunk;
            off += chunk;
        }
        CUDA_CHECK(cudaStreamSynchronize(eng.stream));
        if (d_img_embs) cudaFree(d_img_embs);
        st.prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tp0).count();

        std::vector<int> history = prompt;
        gen_out.push_back(last_pred);
        history.push_back(last_pred);
        on_token(last_pred);
        eng.lookup.reset();

        kv_tokens = history;
        kv_had_img = !imgs.empty();

        if (is_eos(last_pred) || max_new <= 1) {
            st.emitted = 1;
            kv_tokens.resize((size_t)pos); // last_pred itself is not in the KV cache yet
            return st;
        }

        auto tg0 = std::chrono::high_resolution_clock::now();
        int anchor = last_pred;
        int cur_pos = pos;
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        while ((int)gen_out.size() < max_new) {
            if (!use_spec) {
                auto v0 = std::chrono::high_resolution_clock::now();
                eng.run_forward(1, cur_pos, &anchor, h_out, true, false);
                st.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - v0).count();
                int nxt;
                if (scfg.temperature <= 0.0f) {
                    nxt = h_out[0];
                } else {
                    get_row_top_cands(eng, 1, MG_VOCAB, h_topk_ws, d_topk_ws);
                    build_target_probs(h_topk_ws.data(), scfg, probs);
                    nxt = sample_from_probs(probs, -1, rng);
                }
                gen_out.push_back(nxt); history.push_back(nxt); kv_tokens.push_back(nxt);
                on_token(nxt);
                anchor = nxt; cur_pos += 1; st.rounds++;
                if (is_eos(nxt)) break;
                continue;
            }

            if (tree_m > 0) {
                int lk_buf[64];
                int lk_n = 0;
                if (spec_mode == "auto") {
                    lk_n = eng.lookup.propose(history.data(), history.size(), lk_buf, std::min(63, tree_m - 1));
                }
                MgDraftTree tr;
                bool pure_lk = (lk_n >= 8);
                bool used_gpu_sel = false;
                if (pure_lk) {
                    int chain_toks[64];
                    chain_toks[0] = anchor;
                    for (int k = 0; k < lk_n; ++k) chain_toks[k + 1] = lk_buf[k];
                    mg_build_chain_tree(tr, chain_toks, lk_n + 1);
                    st.lk_rounds++; st.lk_prop += lk_n;
                } else if (tree_cfg.sel_alpha > 0.0f) {
                    MgTreeBuildCfg tc = tree_cfg;
                    tc.budget = tree_m;
                    auto d0 = std::chrono::high_resolution_clock::now();
                    eng.run_draft_sel_tree(cur_pos, anchor, (lk_n >= 3 ? lk_buf : nullptr), (lk_n >= 3 ? lk_n : 0), tc, tr);
                    st.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - d0).count();
                    used_gpu_sel = true;
                    if (tree_adaptive) {
                        int m_opt = mg_pick_adaptive_m(tr, cur_pos, tree_m);
                        tr.truncate_to(m_opt);
                        used_gpu_sel = false;
                    }
                    st.df_rounds++; st.df_prop += (tr.M - 1);
                } else {
                    float h_tv[MG_TREE_SLOTS * MG_TREE_TOPK];
                    int   h_ti[MG_TREE_SLOTS * MG_TREE_TOPK];
                    auto d0 = std::chrono::high_resolution_clock::now();
                    eng.run_draft_topk(cur_pos, anchor, nullptr, h_tv, h_ti);
                    st.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - d0).count();
                    MgTreeBuildCfg tc = tree_cfg;
                    tc.budget = tree_m;
                    mg_build_best_first_tree(tr, anchor, h_tv, h_ti, tc, (lk_n >= 3 ? lk_buf : nullptr), (lk_n >= 3 ? lk_n : 0));
                    if (tree_adaptive) {
                        int m_opt = mg_pick_adaptive_m(tr, cur_pos, tree_m);
                        tr.truncate_to(m_opt);
                    }
                    st.df_rounds++; st.df_prop += (tr.M - 1);
                }

                auto v0 = std::chrono::high_resolution_clock::now();
                eng.run_forward_tree(tr, cur_pos, h_out, used_gpu_sel);
                st.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - v0).count();

                int accepted = 0, path[64], path_len = 0;
                bool hit_eos = false;
                if (scfg.temperature <= 0.0f) {
                    int u = 0;
                    path[path_len++] = 0;
                    while (true) {
                        int pred = h_out[u];
                        int ch = tr.find_child(u, pred);
                        if (ch >= 0) {
                            accepted++;
                            gen_out.push_back(pred); history.push_back(pred); kv_tokens.push_back(pred);
                            on_token(pred);
                            if (is_eos(pred) || (int)gen_out.size() >= max_new) { hit_eos = true; break; }
                            u = ch;
                            path[path_len++] = u;
                        } else {
                            gen_out.push_back(pred); history.push_back(pred); kv_tokens.push_back(pred);
                            on_token(pred);
                            anchor = pred;
                            if (is_eos(pred) || (int)gen_out.size() >= max_new) hit_eos = true;
                            break;
                        }
                    }
                } else {
                    get_row_top_cands(eng, tr.M, MG_VOCAB, h_topk_ws, d_topk_ws);
                    int u = 0;
                    path[path_len++] = 0;
                    while (true) {
                        build_target_probs(h_topk_ws.data() + (size_t)u * DF_MG_TOPK_TILES * 16, scfg, probs);
                        int tok = sample_from_probs(probs, -1, rng);
                        int ch = tr.find_child(u, tok);
                        if (ch >= 0) {
                            accepted++;
                            gen_out.push_back(tok); history.push_back(tok); kv_tokens.push_back(tok);
                            on_token(tok);
                            if (is_eos(tok) || (int)gen_out.size() >= max_new) { hit_eos = true; break; }
                            u = ch;
                            path[path_len++] = u;
                        } else {
                            gen_out.push_back(tok); history.push_back(tok); kv_tokens.push_back(tok);
                            on_token(tok);
                            anchor = tok;
                            if (is_eos(tok) || (int)gen_out.size() >= max_new) hit_eos = true;
                            break;
                        }
                    }
                }
                if (pure_lk) { eng.lookup.report_outcome(accepted, lk_n); st.lk_acc += accepted; }
                else { st.df_acc += accepted; }

                auto i0 = std::chrono::high_resolution_clock::now();
                // Commit KV for all accepted path nodes + ingest taps into DFlash-2 (chunked <= 32 for long lookup chains)
                for (int off = 0; off < path_len; off += 32) {
                    int cnt = std::min(32, path_len - off);
                    eng.commit_tree_path_and_ingest(path + off, cnt, cur_pos + off);
                }
                st.ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - i0).count();

                cur_pos += path_len;
                st.rounds++;
                if (hit_eos) break;
                continue;
            }

            int draft_buf[32];
            int use_lk = 0, n_draft = 0;
            if (spec_mode == "auto") {
                n_draft = eng.lookup.propose(history.data(), history.size(), draft_buf + 1, 31);
                if (n_draft >= 4) { use_lk = 1; draft_buf[0] = anchor; }
            }

            int verify_M = 16;
            if (use_lk) {
                verify_M = (n_draft + 1 > 16) ? 32 : 16;
                for (int k = n_draft + 1; k < verify_M; ++k) draft_buf[k] = 0;
                st.lk_rounds++; st.lk_prop += n_draft;
            } else {
                auto d0 = std::chrono::high_resolution_clock::now();
                eng.run_draft(cur_pos, anchor, draft_buf);
                st.draft_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - d0).count();
                n_draft = 15; verify_M = 16;
                st.df_rounds++; st.df_prop += 15;
            }

            auto v0 = std::chrono::high_resolution_clock::now();
            eng.run_forward(verify_M, cur_pos, draft_buf, h_out, true, true);
            st.verify_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - v0).count();

            int accepted = 0;
            bool hit_eos = false;
            if (scfg.temperature <= 0.0f) {
                // Exact lossless greedy verification
                for (int i = 0; i < n_draft; ++i) {
                    int pred = h_out[i];
                    if (pred == draft_buf[i + 1]) {
                        accepted++;
                        gen_out.push_back(pred); history.push_back(pred); kv_tokens.push_back(pred);
                        on_token(pred);
                        if (is_eos(pred) || (int)gen_out.size() >= max_new) { hit_eos = true; break; }
                    } else {
                        gen_out.push_back(pred); history.push_back(pred); kv_tokens.push_back(pred);
                        on_token(pred);
                        anchor = pred;
                        if (is_eos(pred) || (int)gen_out.size() >= max_new) hit_eos = true;
                        goto after_verify;
                    }
                }
                if (!hit_eos) {
                    int bonus = h_out[n_draft];
                    gen_out.push_back(bonus); history.push_back(bonus); kv_tokens.push_back(bonus);
                    on_token(bonus);
                    anchor = bonus;
                    if (is_eos(bonus) || (int)gen_out.size() >= max_new) hit_eos = true;
                }
            } else {
                // Exact lossless Dirac speculative rejection sampling (p_target exact!)
                get_row_top_cands(eng, verify_M, MG_VOCAB, h_topk_ws, d_topk_ws);
                for (int i = 0; i < n_draft; ++i) {
                    int dtok = draft_buf[i + 1];
                    build_target_probs(h_topk_ws.data() + (size_t)i * DF_MG_TOPK_TILES * 16, scfg, probs);
                    float pd = 0.0f;
                    for (const auto& c : probs) if (c.id == dtok) { pd = c.v; break; }
                    if (pd > 0.0f && u01(rng) < pd) {
                        accepted++;
                        gen_out.push_back(dtok); history.push_back(dtok); kv_tokens.push_back(dtok);
                        on_token(dtok);
                        if (is_eos(dtok) || (int)gen_out.size() >= max_new) { hit_eos = true; break; }
                    } else {
                        int nxt = sample_from_probs(probs, dtok, rng);
                        gen_out.push_back(nxt); history.push_back(nxt); kv_tokens.push_back(nxt);
                        on_token(nxt);
                        anchor = nxt;
                        if (is_eos(nxt) || (int)gen_out.size() >= max_new) hit_eos = true;
                        goto after_verify;
                    }
                }
                if (!hit_eos) {
                    build_target_probs(h_topk_ws.data() + (size_t)n_draft * DF_MG_TOPK_TILES * 16, scfg, probs);
                    int bonus = sample_from_probs(probs, -1, rng);
                    gen_out.push_back(bonus); history.push_back(bonus); kv_tokens.push_back(bonus);
                    on_token(bonus);
                    anchor = bonus;
                    if (is_eos(bonus) || (int)gen_out.size() >= max_new) hit_eos = true;
                }
            }
        after_verify:
            if (use_lk) { eng.lookup.report_outcome(accepted, n_draft); st.lk_acc += accepted; }
            else { st.df_acc += accepted; }

            int n_ingest = accepted + 1;
            auto i0 = std::chrono::high_resolution_clock::now();
            CUDA_CHECK(cudaMemcpyAsync(eng.d_pos0, &cur_pos, 4, cudaMemcpyHostToDevice, eng.stream));
            eng.df.ingest_context_taps(eng.ws_taps, n_ingest, eng.d_pos0, eng.stream);
            CUDA_CHECK(cudaStreamSynchronize(eng.stream));
            st.ingest_ms += std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - i0).count();

            cur_pos += n_ingest;
            st.rounds++;
            if (hit_eos) break;
        }
        st.gen_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tg0).count();
        st.emitted = (int)gen_out.size() - 1;
        // Trim kv_tokens to exact positions written in KV cache (cur_pos tokens committed)
        if ((int)kv_tokens.size() > cur_pos) kv_tokens.resize(cur_pos);
        return st;
    }
};

int main(int argc, char** argv) {
    std::vector<std::string> args;
#ifdef _WIN32
    if (const wchar_t* cb = _wgetenv(L"MG_CUDA_BIN")) {
        if (cb[0]) SetDllDirectoryW(cb);
    }
    int wargc = 0;
    LPWSTR* wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv && wargc > 0) {
        args.reserve(wargc);
        for (int i = 0; i < wargc; ++i) {
            int nb = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::string u(nb > 0 ? nb - 1 : 0, '\0');
            if (nb > 1) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, &u[0], nb, nullptr, nullptr);
            args.push_back(std::move(u));
        }
        LocalFree(wargv);
    } else
#endif
    {
        args.reserve(argc);
        for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
    }
    const int nargs = (int)args.size();

    std::string target_dir = "models/Muse-Glimmer-1.5-30B-NVFP4";
    std::string asst_dir   = "models/Muse-Glimmer-1.5-30B-NVFP4-assistant";
    std::string shortlist  = "engine/draft_shortlist_jaen_131072.bin";
    std::string spec_mode  = "auto";
    std::string ids_str    = "200000,128000,9906";
    std::string ids_file   = "";
    std::string img_path   = "";
    int img_gh = 0, img_gw = 0;
    int max_new = 256;
    int ctx_len = 131072;
    int tap_off = 0;
    int eng_df_mode = 3;
    float sel_scale = 0.0f;
    int sel_flags = 0;
    bool df_qconv = false;
    float df_swi_gs = 0.0f;
    bool df_swa_tc = true;
    bool tree_adaptive = false;
    bool sel_diag = false;
    bool use_graphs = true;
    bool use_short  = true;
    bool stdio_mode = false;
    int  tree_m = 0;
#ifdef MG_PHOTON_KV
    int  ph_top_blk = 16384;
    int  ph_min_blk = 512;
    bool ph_use_mu = true;
    int  pf_chunk_pref = 2688;
    int  pf_pad_min = 2;
#endif
    MgTreeBuildCfg tree_cfg;
    SampleCfg scfg;

    for (int i = 1; i < nargs; ++i) {
        const std::string& a = args[i];
        if (a == "-h" || a == "--help") {
            printf("Muse Glimmer 1.5 PHOTON-gamma Engine (Desktop RTX 5090 sm_120a)\n"
                   "Usage: muse-glimmer-engine.exe [options]\n"
                   "  --target <dir>            Target model dir (default: models/Muse-Glimmer-1.5-30B-NVFP4)\n"
                   "  --asst <dir>              DFlash-2 assistant dir\n"
                   "  --shortlist <bin>         Draft shortlist binary (--no-shortlist to disable)\n"
                   "  --ctx <int>               Max context length (up to 1048576; default: 131072)\n"
                   "  --spec <auto|dflash|none> Speculative decoding mode (default: auto)\n"
                   "  --tree-m <int>            Speculative tree budget (e.g. 48)\n"
                   "  --photon-top-blocks <int> Selected global KV blocks, 0..16384 (default: 16384 = no selection up to 262K tokens; 512 = fastest, less accurate)\n"
                   "  --photon-min-blocks <int> Min blocks before sparse selection (default: 512)\n"
                   "  --pf-chunk <int>          Prefill chunk: 512|1024|1280|2048|2560|2688 (default: 2688)\n"
                   "  --stdio                   Run persistent line-protocol server mode (used by server.py)\n"
                   "  --ids <csv> / --ids-file <path>  CLI token IDs input\n"
                   "  --max-new <int> --temp <f> --top-p <f> --top-k <int> --seed <u32>\n");
            return 0;
        }
        else if (a == "--target" && i + 1 < nargs) target_dir = args[++i];
        else if (a == "--asst" && i + 1 < nargs) asst_dir = args[++i];
        else if (a == "--shortlist" && i + 1 < nargs) { shortlist = args[++i]; use_short = true; }
        else if (a == "--no-shortlist") use_short = false;
        else if (a == "--no-graphs") use_graphs = false;
        else if (a == "--spec" && i + 1 < nargs) spec_mode = args[++i];
        else if (a == "--tree-m" && i + 1 < nargs) tree_m = std::atoi(args[++i].c_str());
        else if (a == "--tree-beta" && i + 1 < nargs) tree_cfg.beta_off = (float)std::atof(args[++i].c_str());
        else if (a == "--tree-temp" && i + 1 < nargs) tree_cfg.prob_temp = (float)std::atof(args[++i].c_str());
        else if (a == "--tree-sel-alpha" && i + 1 < nargs) tree_cfg.sel_alpha = (float)std::atof(args[++i].c_str());
        else if (a == "--tree-keep-spine" && i + 1 < nargs) tree_cfg.keep_spine = (std::atoi(args[++i].c_str()) != 0);
        else if (a == "--tree-max-k-root" && i + 1 < nargs) tree_cfg.max_k_root = std::atoi(args[++i].c_str());
        else if (a == "--tree-max-k-mid" && i + 1 < nargs) tree_cfg.max_k_mid = std::atoi(args[++i].c_str());
        else if (a == "--tree-adaptive" && i + 1 < nargs) tree_adaptive = (std::atoi(args[++i].c_str()) != 0);
        else if (a == "--ids" && i + 1 < nargs) ids_str = args[++i];
        else if (a == "--ids-file" && i + 1 < nargs) ids_file = args[++i];
        else if (a == "--img-patches" && i + 1 < nargs) img_path = args[++i];
        else if (a == "--img-gh" && i + 1 < nargs) img_gh = std::atoi(args[++i].c_str());
        else if (a == "--img-gw" && i + 1 < nargs) img_gw = std::atoi(args[++i].c_str());
        else if (a == "--max-new" && i + 1 < nargs) max_new = std::atoi(args[++i].c_str());
        else if (a == "--ctx" && i + 1 < nargs) ctx_len = std::atoi(args[++i].c_str());
        else if (a == "--tap-off" && i + 1 < nargs) tap_off = std::atoi(args[++i].c_str());
        else if (a == "--df-mode" && i + 1 < nargs) eng_df_mode = std::atoi(args[++i].c_str());
        else if (a == "--sel-scale" && i + 1 < nargs) sel_scale = (float)std::atof(args[++i].c_str());
        else if (a == "--sel-flags" && i + 1 < nargs) sel_flags = std::atoi(args[++i].c_str());
        else if (a == "--df-qconv" && i + 1 < nargs) df_qconv = (std::atoi(args[++i].c_str()) != 0);
        else if (a == "--df-swi-gs" && i + 1 < nargs) df_swi_gs = (float)std::atof(args[++i].c_str());
        else if (a == "--df-swa-tc" && i + 1 < nargs) df_swa_tc = (std::atoi(args[++i].c_str()) != 0);
        else if (a == "--sel-diag") sel_diag = true;
        else if (a == "--temp" && i + 1 < nargs) scfg.temperature = (float)std::atof(args[++i].c_str());
        else if (a == "--top-p" && i + 1 < nargs) scfg.top_p = (float)std::atof(args[++i].c_str());
        else if (a == "--top-k" && i + 1 < nargs) scfg.top_k = std::atoi(args[++i].c_str());
        else if (a == "--seed" && i + 1 < nargs) scfg.seed = (uint32_t)std::strtoul(args[++i].c_str(), nullptr, 10);
#ifdef MG_PHOTON_KV
        else if (a == "--photon-top-blocks" && i + 1 < nargs) ph_top_blk = std::atoi(args[++i].c_str());
        else if (a == "--photon-min-blocks" && i + 1 < nargs) ph_min_blk = std::atoi(args[++i].c_str());
        else if (a == "--photon-no-mu") ph_use_mu = false;
        else if (a == "--pf-pad-min" && i + 1 < nargs) pf_pad_min = std::atoi(args[++i].c_str());
        else if (a == "--pf-chunk" && i + 1 < nargs) pf_chunk_pref = std::atoi(args[++i].c_str());
#endif
        else if (a == "--stdio") stdio_mode = true;
    }
    (void)sel_diag;

#ifdef MG_PHOTON_KV
    if (ph_top_blk > PF_PH_TOP_MAX) {
        fprintf(stderr, "[Warn] --photon-top-blocks=%d exceeds max %d; clamping to %d.\n", ph_top_blk, PF_PH_TOP_MAX, PF_PH_TOP_MAX);
        ph_top_blk = PF_PH_TOP_MAX;
    }
    if (pf_chunk_pref != 512 && pf_chunk_pref != 1024 && pf_chunk_pref != 1280 &&
        pf_chunk_pref != 2048 && pf_chunk_pref != 2560 && pf_chunk_pref != 2688) {
        fprintf(stderr, "[Warn] --pf-chunk=%d unsupported (valid: 512,1024,1280,2048,2560,2688); using 2688.\n", pf_chunk_pref);
        pf_chunk_pref = 2688;
    }
#endif

    MgEngine eng;
    eng.use_graphs = use_graphs;
    eng.use_shortlist = use_short;
    eng.tap_offset = tap_off;
    eng.df.df_mode = eng_df_mode;
    eng.df.sel_scale = sel_scale;
    eng.df.sel_flags = sel_flags;
    eng.df.fast_qconv = df_qconv;
    eng.df.swiglu_gs = df_swi_gs;
    eng.df.fast_swa_tc = df_swa_tc;
    eng.df.tree_sel_alpha = (tree_m > 0) ? tree_cfg.sel_alpha : 0.0f;
#ifdef MG_PHOTON_KV
    eng.ph_top_blk = ph_top_blk;
    eng.ph_min_sparse_blk = ph_min_blk;
    eng.ph_use_mu = ph_use_mu;
    eng.pf_chunk_pref = pf_chunk_pref;
    eng.pf_pad_min = pf_pad_min;
#endif
    if (!eng.load(target_dir, (spec_mode == "none") ? "" : asst_dir, use_short ? shortlist.c_str() : nullptr, ctx_len)) {
        return 1;
    }
    GenSession sess(eng);

    if (stdio_mode) {
        // Warmup graphs once so first chat message is instant
        std::vector<int> dummy = {200000, 128000, 9906};
        std::vector<int> go;
        sess.generate(dummy, {}, 18, {200001}, spec_mode, {0.0f, 0.95f, 64, 0}, false, go, [](int){}, tree_cfg, tree_m, tree_adaptive);
#ifdef MG_PHOTON_KV
        // Build every cuBLASLt prefill plan at startup so no chat request pays the one-time algo search
        for (int n : {100, 200, 300, 500, 1024, 1280, 2048, 2688}) {
            std::vector<int> wp((size_t)n, 9906); wp[0] = 200000;
            sess.generate(wp, {}, 1, {200001}, spec_mode, {0.0f, 0.95f, 64, 0}, false, go, [](int){}, tree_cfg, tree_m, tree_adaptive);
        }
#endif
        sess.kv_tokens.clear();
        printf("READY ctx=%d shortlist=%d tree_m=%d\n", ctx_len, use_short ? 1 : 0, tree_m);
        fflush(stdout);

        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "PING") { printf("PONG\n"); fflush(stdout); continue; }
            if (line == "QUIT") { break; }
            if (line == "RESET") { sess.kv_tokens.clear(); sess.kv_had_img = false; printf("OK\n"); fflush(stdout); continue; }
            if (line.rfind("GEN ", 0) == 0) {
                // Format: GEN <max_new> <temp> <top_p> <top_k> <n_img> [<path> <gh> <gw> ...] <ids_csv>
                std::istringstream iss(line.substr(4));
                int req_max = 1024, req_topk = 64, n_img = 0;
                float req_temp = 0.0f, req_topp = 0.95f;
                if (!(iss >> req_max >> req_temp >> req_topp >> req_topk >> n_img) ||
                    !std::isfinite(req_temp) || !std::isfinite(req_topp) || n_img < 0 || n_img > 64) {
                    printf("ERR invalid_gen_header\n");
                    fflush(stdout);
                    continue;
                }
                std::vector<ImgSpec> imgs;
                bool img_ok = true;
                for (int i = 0; i < n_img; ++i) {
                    ImgSpec im;
                    if (!(iss >> im.path >> im.gh >> im.gw) || im.gh <= 0 || im.gw <= 0 ||
                        (im.gh % 2) != 0 || (im.gw % 2) != 0 || (int64_t)im.gh * im.gw > 65536) {
                        img_ok = false;
                        break;
                    }
                    im.path = percent_decode(im.path);
                    imgs.push_back(im);
                }
                std::string ids_csv;
                if (!img_ok || !(iss >> ids_csv)) {
                    printf("ERR invalid_gen_args\n");
                    fflush(stdout);
                    continue;
                }
                std::vector<int> prompt = parse_ids(ids_csv.c_str());
                if (prompt.empty() || (int)prompt.size() >= ctx_len - 4) {
                    printf("ERR prompt_out_of_range\n");
                    fflush(stdout);
                    continue;
                }
                SampleCfg rcfg{std::max(0.0f, req_temp), std::max(0.0f, std::min(1.0f, req_topp)), std::max(0, req_topk), 0};
                std::vector<int> gen;
                RunStats st = sess.generate(prompt, imgs, req_max, {200001, 200008}, spec_mode, rcfg, true, gen,
                    [](int tok) { printf("TOK %d\n", tok); fflush(stdout); }, tree_cfg, tree_m, tree_adaptive);
                double tps = st.gen_ms > 0.0 ? (st.emitted / (st.gen_ms / 1e3)) : 0.0;
                printf("DONE emitted=%d prefill_ms=%.1f vis_ms=%.1f gen_ms=%.1f tps=%.1f rounds=%d reuse=%d df=%d/%d lk=%d/%d\n",
                       st.emitted, st.prefill_ms, st.vis_ms, st.gen_ms, tps, st.rounds, st.reused,
                       st.df_acc, st.df_prop, st.lk_acc, st.lk_prop);
                fflush(stdout);
            } else {
                printf("ERR unknown_cmd\n");
                fflush(stdout);
            }
        }
        return 0;
    }

    // CLI mode
    std::vector<int> prompt;
    if (!ids_file.empty()) {
        FILE* fp = win_fopen_rb(ids_file);
        if (!fp) { fprintf(stderr, "Cannot open ids file %s\n", ids_file.c_str()); return 1; }
        fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
        std::string buf(sz, '\0');
        fread(&buf[0], 1, sz, fp); fclose(fp);
        prompt = parse_ids(buf.c_str());
    } else {
        prompt = parse_ids(ids_str.c_str());
    }
    if (prompt.empty()) { fprintf(stderr, "Empty prompt ids\n"); return 1; }
    std::vector<ImgSpec> imgs;
    if (!img_path.empty() && img_gh > 0 && img_gw > 0) imgs.push_back({img_path, img_gh, img_gw});

    std::vector<int> gen;
    RunStats st = sess.generate(prompt, imgs, max_new, {200001}, spec_mode, scfg, false, gen, [](int){}, tree_cfg, tree_m, tree_adaptive);
    if (st.vis_ms > 0.0) printf("[Vision] %dx%d (%d tok) encoded in %.1f ms\n", img_gh, img_gw, (img_gh * img_gw) / 4, st.vis_ms);
    printf("[Prefill] %zu tok in %.1f ms (%.1f tok/s) | first_tok=%d\n",
           prompt.size(), st.prefill_ms, st.prefill_ms > 0 ? prompt.size() / (st.prefill_ms / 1e3) : 0.0,
           gen.empty() ? -1 : gen[0]);
    double tps = st.gen_ms > 0 ? st.emitted / (st.gen_ms / 1e3) : 0.0;
    printf("[Gen] spec=%s tree_m=%d beta=%.2f shortlist=%d tap_off=%d graphs=%d temp=%.2f | emitted=%d tok in %.1f ms = %.1f tok/s | rounds=%d (avg %.2f tok/rnd)\n",
           spec_mode.c_str(), tree_m, tree_cfg.beta_off, use_short ? 1 : 0, tap_off, use_graphs ? 1 : 0, scfg.temperature,
           st.emitted, st.gen_ms, tps, st.rounds, st.rounds ? (double)st.emitted / st.rounds : 0.0);
    if (st.rounds > 0) {
        printf("[Breakdown] draft=%.2f ms/rnd | verify=%.2f ms/rnd | ingest=%.2f ms/rnd | DF=%d/%d (%.1f%%) | LK=%d/%d (%.1f%%)\n",
               st.draft_ms / std::max(1, st.df_rounds),
               st.verify_ms / st.rounds,
               st.ingest_ms / st.rounds,
               st.df_acc, st.df_prop, st.df_prop ? 100.0 * st.df_acc / st.df_prop : 0.0,
               st.lk_acc, st.lk_prop, st.lk_prop ? 100.0 * st.lk_acc / st.lk_prop : 0.0);
    }
    printf("OUT_IDS:");
    for (int i = 0; i < (int)gen.size(); ++i) printf("%s%d", i ? "," : "", gen[i]);
    printf("\n");
    return 0;
}
