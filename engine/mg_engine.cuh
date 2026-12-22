#pragma once
#include "nvfp4_kernels.cuh"
#include "attention.cuh"
#include "tc_attn.cuh"
#include "tree_attn.cuh"
#ifdef MG_PHOTON_KV
#include "photon_mg_kv.cuh"
#include "prefill_fast.cuh"
#endif
#include "mg_tree.hpp"
#include "dflash2_mg.cuh"
#include "muse_vision.cuh"
#include "spec_lookup.hpp"
#include "safetensors_loader.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

__global__ void mg_fill_mask_block_kernel(int* __restrict__ out_toks, const int* __restrict__ anchor_dev, int B, int mask_id) {
    int i = threadIdx.x;
    if (i == 0) out_toks[0] = *anchor_dev;
    else if (i < B) out_toks[i] = mask_id;
}

__global__ void mg_argmax_rows_kernel(const float* __restrict__ logits, int* __restrict__ out_ids, int V) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const float* rp = logits + (size_t)row * V;
    float best_v = -1e30f; int best_i = 0;
    for (int i = tid; i < V; i += 256) {
        float v = rp[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sv[256]; __shared__ int si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_ids[row] = si[0];
}

__global__ void mg_inject_vision_rows_kernel(
    float* __restrict__ ws_res, const int* __restrict__ tok_ids,
    const float* __restrict__ img_embs, int img_base_row, int n_img_toks,
    int M, int H, int* __restrict__ d_cursor)
{
    int m = blockIdx.x;
    if (m >= M) return;
    if (tok_ids[m] != MG_IMG_TOK_ID) return;
    __shared__ int s_idx;
    if (threadIdx.x == 0) s_idx = atomicAdd(d_cursor, 1);
    __syncthreads();
    int idx = s_idx;
    if (idx >= 0 && idx < n_img_toks) {
        const float* src = img_embs + (size_t)idx * H;
        float* dst = ws_res + (size_t)m * H;
        for (int i = threadIdx.x; i < H; i += blockDim.x) dst[i] = src[i];
    }
    (void)img_base_row;
}

__global__ void mg_capture_tap_kernel(const float* __restrict__ src, float* __restrict__ dst_cat, int M, int H, int tap_idx) {
    int m = blockIdx.y;
    if (m >= M) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) dst_cat[((size_t)m * DF_MG_TAPS + tap_idx) * H + i] = src[(size_t)m * H + i];
}

struct MgLayerWeights {
    bool is_global = false;
    const __nv_bfloat16* input_ln = nullptr;
    const __nv_bfloat16* post_attn_ln = nullptr;
    const __nv_bfloat16* pre_ffn_ln = nullptr;
    const __nv_bfloat16* post_ffn_ln = nullptr;
    Nvfp4Linear qkvg; // fused [Q(4096), K(256), V(256), Gate(4096)] = [8704, 6656]
    float4 qkvg_s2 = {1, 1, 1, 1};
    Nvfp4Linear o;
    Nvfp4Linear mlp_gu; // fused [Gate(19968), Up(19968)]
    float mlp_in_scale = 0.0f;
    float mlp_gate_s2 = 1.0f, mlp_up_s2 = 1.0f;
    Nvfp4Linear mlp_down;
};

struct MgEngine {
    SafetensorsDir st;
    int max_ctx = 131072;

    uint8_t* emb_q = nullptr;
    uint8_t* emb_s = nullptr;
    float emb_scale_2 = 1.0f;
    Nvfp4Linear lm_head;
    const __nv_bfloat16* final_norm = nullptr;
    MgLayerWeights layers[MG_LAYERS];

    __nv_bfloat16* swa_k[MG_LAYERS] = {};
    __nv_bfloat16* swa_v[MG_LAYERS] = {};
    __nv_fp8_storage_t* glb_k[MG_LAYERS] = {};
    __nv_fp8_storage_t* glb_v[MG_LAYERS] = {};
    float* glb_ks[MG_LAYERS] = {};
    float* glb_vs[MG_LAYERS] = {};

    // Tiny L2-hot per-layer tree KV scratch (~3.0 MB total for ALL 52 layers!)
    __nv_bfloat16* tree_sk[MG_LAYERS] = {};
    __nv_bfloat16* tree_sv[MG_LAYERS] = {};
    __nv_fp8_storage_t* tree_gk[MG_LAYERS] = {};
    __nv_fp8_storage_t* tree_gv[MG_LAYERS] = {};
    float* tree_gks[MG_LAYERS] = {};
    float* tree_gvs[MG_LAYERS] = {};
    MgTreeKvTable* d_tree_kv = nullptr;
#ifdef MG_PHOTON_KV
    MgPhotonLayer  ph[MG_LAYERS] = {};
    __nv_bfloat16* ph_tree_gk[MG_LAYERS] = {};
    __nv_bfloat16* ph_tree_gv[MG_LAYERS] = {};
    MgPhotonKvTable* d_ph_tbl = nullptr;
    float*   ws_qrot = nullptr;
    __nv_bfloat16* ws_qrot_bf16 = nullptr;
    int8_t*  ws_qi8 = nullptr;
    float*   ws_qsc = nullptr;
    float*   ph_scores = nullptr;
    int*     ph_sel_ids = nullptr;
    int      ph_top_blk = 256;
    int      ph_min_sparse_blk = 512;
    bool     ph_use_mu = true;
    int      pf_pad_min = 2;       // min tail length for the single padded prefill pass (huge value = 32/16/1-token steps)
    int      pf_chunk_pref = 2560; // runtime-tunable: 1280, 2048, 2560, 2688
    // Dedicated M=2048/1024/512 cuBLASLt NVFP4 prefill workspace (v6: BF16 res/ao, zero pf_attn_sp on L2 path!)
    __nv_bfloat16* pf_res_bf16 = nullptr;
    __nv_bfloat16* pf_d_bf16 = nullptr;
    __nv_bfloat16* pf_ao_bf16 = nullptr;
    __nv_bfloat16* pf_qb = nullptr;
    __nv_bfloat16* pf_qrot_bf16 = nullptr;
    int8_t*        pf_qi8 = nullptr;
    float*         pf_qsc = nullptr;
    float*         pf_attn_sp = nullptr;
    __nv_bfloat16* pf_ph_k_l2 = nullptr;
    __nv_bfloat16* pf_ph_v_l2 = nullptr;
    uint8_t*       pf_k8_l2 = nullptr;
    uint8_t*       pf_v8_l2 = nullptr;
    float*         pf_ks8_l2 = nullptr;
    float*         pf_vs8_l2 = nullptr;
    float*         pf_vmax_l2 = nullptr;
    float*         pf_taps = nullptr;
    uint8_t*       pf_lt_b = nullptr;
    uint8_t*       pf_lt_bs = nullptr;
    uint8_t*       pf_lt_b2 = nullptr;
    uint8_t*       pf_lt_bs2 = nullptr;
    void*          pf_lt_ws = nullptr;
    size_t         pf_lt_ws_sz = 64 * 1024 * 1024;
    float*         pf_rs = nullptr;
    float*         pf_rs2 = nullptr;
    int*           pf_in_toks = nullptr;
    int*           pf_sub_pos = nullptr;
    cublasLtHandle_t pf_lt = nullptr;
    PfLtPlan       pf_plans[9][4] = {}; // [6=128, 7=256, 8=384, 0=512, 1=1024, 2=1280, 3=2048, 4=2560, 5=2688][0=qkvg, 1=o, 2=gu, 3=dn]
#endif
    int*      d_tree_depth = nullptr;
    uint64_t* d_tree_mask = nullptr;
    int*      d_path_nodes = nullptr;
    int*      d_lk_toks = nullptr;
    int*      d_lk_len = nullptr;
    MgDraftTree* d_tree_out = nullptr;
    float*    ws_taps_acc = nullptr;

    DFlashMgModel df;
    PromptLookupDrafter lookup;

    static constexpr int MAX_M = 64;
    float* ws_res = nullptr;
    float* ws_n = nullptr;
    float* ws_qkvg = nullptr;     // [32, 8704]
    float* ws_sk = nullptr;       // [4, 32, 8704] Split-K partial buffer (4.46 MB, L2 hot!)
    __nv_bfloat16* ws_qb = nullptr;
    float* ws_attn_sp = nullptr;  // [32, 32, 32, 132]
    float* ws_ao = nullptr;       // [32, 4096]
    float* ws_sub = nullptr;
    float* ws_gu = nullptr;       // [32, 19968] fused SwiGLU output!
    float* ws_logits = nullptr;
    float* ws_taps = nullptr;
    uint2* ws_xq = nullptr;
    uint32_t* ws_xs = nullptr;
    float* ws_rs = nullptr;
    uint2* ws_xq2 = nullptr;
    uint32_t* ws_xs2 = nullptr;
    float* ws_rs2 = nullptr;
    int*   d_in_toks = nullptr;
    int*   d_out_ids = nullptr;
    int*   d_pos0 = nullptr;
    int*   d_anchor = nullptr;

    cudaStream_t stream = nullptr;
    cudaGraph_t g_fwd_s[65] = {};
    cudaGraphExec_t ge_fwd_s[65] = {};
    cudaGraph_t g_fwd_l[65] = {};
    cudaGraphExec_t ge_fwd_l[65] = {};
    cudaGraph_t g_tree_s[65] = {};
    cudaGraphExec_t ge_tree_s[65] = {};
    cudaGraph_t g_tree_l[65] = {};
    cudaGraphExec_t ge_tree_l[65] = {};
    cudaGraph_t g_draft = nullptr;
    cudaGraphExec_t ge_draft = nullptr;
    cudaGraph_t g_draft_sel = nullptr;
    cudaGraphExec_t ge_draft_sel = nullptr;
    float* tap_dump_dev = nullptr; // optional [8, MG_HIDDEN] last-row residual dump buffer
    int    tap_dump_layers[8] = {-1,-1,-1,-1,-1,-1,-1,-1};
    int    tap_dump_n = 0;

    bool use_graphs = true;
    bool use_shortlist = true;
    int  tap_offset = 0;

    std::vector<void*> allocs;

    template <typename T>
    T* dalloc(size_t n) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        allocs.push_back(p);
        return p;
    }

    const __nv_bfloat16* upload_bf16(const std::string& name) {
        const auto& ti = st.info(name);
        uint8_t* p = dalloc<uint8_t>(ti.nbytes);
        CUDA_CHECK(cudaMemcpy(p, st.ptr(name), ti.nbytes, cudaMemcpyHostToDevice));
        return reinterpret_cast<const __nv_bfloat16*>(p);
    }

    void repack_into(const std::string& base, uint4* dst_q, uint32_t* dst_s, int dst_tile_off, float& s2_out, float& isc_out, bool read_in_sc) {
        const auto& wti = st.info(base + ".weight");
        const auto& sti = st.info(base + ".weight_scale");
        int N = (int)wti.shape[0], K = (int)wti.shape[1] * 2;
        s2_out = st.read_f32_scalar(base + ".weight_scale_2");
        isc_out = (read_in_sc && st.has(base + ".input_scale")) ? st.read_f32_scalar(base + ".input_scale") : 0.0f;
        uint8_t *tq = nullptr, *ts = nullptr;
        CUDA_CHECK(cudaMalloc(&tq, wti.nbytes)); CUDA_CHECK(cudaMalloc(&ts, sti.nbytes));
        CUDA_CHECK(cudaMemcpy(tq, st.ptr(base + ".weight"), wti.nbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ts, st.ptr(base + ".weight_scale"), sti.nbytes, cudaMemcpyHostToDevice));
        repack_nvfp4_mma_kernel<<<dim3(K >> 6, N >> 4), 32>>>(tq, ts, nullptr, dst_q, dst_s, N, K, dst_tile_off);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(tq); cudaFree(ts);
    }

    Nvfp4Linear upload_nvfp4(const std::string& base, bool read_in_sc) {
        const auto& wti = st.info(base + ".weight");
        int N = (int)wti.shape[0], K = (int)wti.shape[1] * 2;
        Nvfp4Linear out;
        out.N = N; out.K = K;
        out.wq = dalloc<uint4>((size_t)(N >> 4) * (K >> 6) * 32);
        out.ws = dalloc<uint32_t>((size_t)(N >> 4) * (K >> 6) * 16);
        repack_into(base, out.wq, out.ws, 0, out.scale_2, out.input_scale, read_in_sc);
        return out;
    }

#ifdef MG_PHOTON_KV
    void upload_lt_into(const std::string& base, uint8_t* dst_rm, uint8_t* dst_sf, int row_off, float& s2_out, float& isc_out, bool read_in_sc) {
        const auto& wti = st.info(base + ".weight");
        const auto& sti = st.info(base + ".weight_scale");
        int N_sub = (int)wti.shape[0], K = (int)wti.shape[1] * 2;
        s2_out = st.read_f32_scalar(base + ".weight_scale_2");
        isc_out = (read_in_sc && st.has(base + ".input_scale")) ? st.read_f32_scalar(base + ".input_scale") : 0.0f;
        CUDA_CHECK(cudaMemcpy(dst_rm + (size_t)row_off * (K >> 1), st.ptr(base + ".weight"), wti.nbytes, cudaMemcpyHostToDevice));
        uint8_t* ts = nullptr;
        CUDA_CHECK(cudaMalloc(&ts, sti.nbytes));
        CUDA_CHECK(cudaMemcpy(ts, st.ptr(base + ".weight_scale"), sti.nbytes, cudaMemcpyHostToDevice));
        pf_swizzle_ws_to_lt_kernel<<<dim3(K >> 6, (N_sub + 15) >> 4), 16>>>(ts, dst_sf, N_sub, K, row_off);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(ts);
    }

    Nvfp4Linear upload_nvfp4_lt(const std::string& base, bool read_in_sc) {
        const auto& wti = st.info(base + ".weight");
        int N = (int)wti.shape[0], K = (int)wti.shape[1] * 2;
        Nvfp4Linear out;
        out.N = N; out.K = K;
        out.w_rm = dalloc<uint8_t>((size_t)N * (K >> 1));
        out.w_sf = dalloc<uint8_t>((size_t)(N >> 7) * (K >> 6) * 512);
        upload_lt_into(base, out.w_rm, out.w_sf, 0, out.scale_2, out.input_scale, read_in_sc);
        return out;
    }
#endif

    bool load(const std::string& target_dir, const std::string& asst_dir, const char* shortlist_bin, int ctx_len) {
        max_ctx = ctx_len;
        auto t0 = std::chrono::high_resolution_clock::now();
        std::vector<std::string> shards = {
            "model-00001-of-00005.safetensors",
            "model-00002-of-00005.safetensors",
            "model-00003-of-00005.safetensors",
            "model-00004-of-00005.safetensors",
            "model-00005-of-00005.safetensors",
        };
        if (!st.open_dir(target_dir, shards)) return false;
        CUDA_CHECK(cudaStreamCreate(&stream));

        {
            const auto& wti = st.info("model.language_model.embed_tokens.weight");
            const auto& sti = st.info("model.language_model.embed_tokens.weight_scale");
            emb_q = dalloc<uint8_t>(wti.nbytes);
            emb_s = dalloc<uint8_t>(sti.nbytes);
            CUDA_CHECK(cudaMemcpy(emb_q, st.ptr("model.language_model.embed_tokens.weight"), wti.nbytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(emb_s, st.ptr("model.language_model.embed_tokens.weight_scale"), sti.nbytes, cudaMemcpyHostToDevice));
            emb_scale_2 = st.read_f32_scalar("model.language_model.embed_tokens.weight_scale_2");
        }
        lm_head = upload_nvfp4("lm_head", false);
        final_norm = upload_bf16("model.language_model.norm.weight");

        for (int l = 0; l < MG_LAYERS; ++l) {
            std::string p = "model.language_model.layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.is_global = ((l % 4) == 3);
            lw.input_ln = upload_bf16(p + "input_layernorm.weight");
            lw.post_attn_ln = upload_bf16(p + "post_attention_layernorm.weight");
            lw.pre_ffn_ln = upload_bf16(p + "pre_feedforward_layernorm.weight");
            lw.post_ffn_ln = upload_bf16(p + "post_feedforward_layernorm.weight");

            // Fuse Q(4096)+K(256)+V(256)+Gate(4096) = 8704 rows!
            lw.qkvg.N = MG_QKVG_DIM; lw.qkvg.K = MG_HIDDEN;
            float dum = 0.0f;
#ifdef MG_PHOTON_KV
            lw.qkvg.w_rm = dalloc<uint8_t>((size_t)MG_QKVG_DIM * (MG_HIDDEN >> 1));
            lw.qkvg.w_sf = dalloc<uint8_t>((size_t)(MG_QKVG_DIM >> 7) * (MG_HIDDEN >> 6) * 512);
            upload_lt_into(p + "self_attn.q_proj",    lw.qkvg.w_rm, lw.qkvg.w_sf, 0,    lw.qkvg_s2.x, dum, false);
            upload_lt_into(p + "self_attn.k_proj",    lw.qkvg.w_rm, lw.qkvg.w_sf, 4096, lw.qkvg_s2.y, dum, false);
            upload_lt_into(p + "self_attn.v_proj",    lw.qkvg.w_rm, lw.qkvg.w_sf, 4352, lw.qkvg_s2.z, dum, false);
            upload_lt_into(p + "self_attn.gate_proj", lw.qkvg.w_rm, lw.qkvg.w_sf, 4608, lw.qkvg_s2.w, dum, false);

            lw.o = upload_nvfp4_lt(p + "self_attn.o_proj", false);

            // Fuse MLP Gate(19968) + Up(19968) -> inline SwiGLU!
            lw.mlp_gu.N = 2 * MG_INTER; lw.mlp_gu.K = MG_HIDDEN;
            lw.mlp_gu.w_rm = dalloc<uint8_t>((size_t)(2 * MG_INTER) * (MG_HIDDEN >> 1));
            lw.mlp_gu.w_sf = dalloc<uint8_t>((size_t)((2 * MG_INTER) >> 7) * (MG_HIDDEN >> 6) * 512);
            float isc_u = 0.0f;
            upload_lt_into(p + "mlp.gate_proj", lw.mlp_gu.w_rm, lw.mlp_gu.w_sf, 0,        lw.mlp_gate_s2, lw.mlp_in_scale, true);
            upload_lt_into(p + "mlp.up_proj",   lw.mlp_gu.w_rm, lw.mlp_gu.w_sf, MG_INTER, lw.mlp_up_s2,   isc_u, true);

            lw.mlp_down = upload_nvfp4_lt(p + "mlp.down_proj", true);
#else
            lw.qkvg.wq = dalloc<uint4>((size_t)(MG_QKVG_DIM >> 4) * (MG_HIDDEN >> 6) * 32);
            lw.qkvg.ws = dalloc<uint32_t>((size_t)(MG_QKVG_DIM >> 4) * (MG_HIDDEN >> 6) * 16);
            repack_into(p + "self_attn.q_proj",    lw.qkvg.wq, lw.qkvg.ws, 0,          lw.qkvg_s2.x, dum, false);
            repack_into(p + "self_attn.k_proj",    lw.qkvg.wq, lw.qkvg.ws, 4096 >> 4,  lw.qkvg_s2.y, dum, false);
            repack_into(p + "self_attn.v_proj",    lw.qkvg.wq, lw.qkvg.ws, 4352 >> 4,  lw.qkvg_s2.z, dum, false);
            repack_into(p + "self_attn.gate_proj", lw.qkvg.wq, lw.qkvg.ws, 4608 >> 4,  lw.qkvg_s2.w, dum, false);

            lw.o = upload_nvfp4(p + "self_attn.o_proj", false);

            // Fuse MLP Gate(19968) + Up(19968) -> inline SwiGLU!
            lw.mlp_gu.N = 2 * MG_INTER; lw.mlp_gu.K = MG_HIDDEN;
            lw.mlp_gu.wq = dalloc<uint4>((size_t)((2 * MG_INTER) >> 4) * (MG_HIDDEN >> 6) * 32);
            lw.mlp_gu.ws = dalloc<uint32_t>((size_t)((2 * MG_INTER) >> 4) * (MG_HIDDEN >> 6) * 16);
            float isc_u = 0.0f;
            repack_into(p + "mlp.gate_proj", lw.mlp_gu.wq, lw.mlp_gu.ws, 0,           lw.mlp_gate_s2, lw.mlp_in_scale, true);
            repack_into(p + "mlp.up_proj",   lw.mlp_gu.wq, lw.mlp_gu.ws, MG_INTER>>4, lw.mlp_up_s2,   isc_u, true);

            lw.mlp_down = upload_nvfp4(p + "mlp.down_proj", true);
#endif

            if (lw.is_global) {
#ifdef MG_PHOTON_KV
                int nb_max = (max_ctx + PH_BLK - 1) / PH_BLK;
                auto& p = ph[l];
                p.max_ctx = max_ctx;
                p.n_blk_max = nb_max;
                p.mu    = dalloc<float>((size_t)MG_KVH * MG_HD);
                p.k4    = dalloc<uint8_t>((size_t)MG_KVH * max_ctx * PH_K_BYTES);
                p.ks    = dalloc<half>((size_t)MG_KVH * max_ctx);
                p.v3    = dalloc<uint8_t>((size_t)MG_KVH * max_ctx * PH_V_BYTES);
                p.vs    = dalloc<half>((size_t)MG_KVH * max_ctx);
                p.kblk  = dalloc<int8_t>((size_t)MG_KVH * nb_max * MG_HD);
                p.kblks = dalloc<half>((size_t)MG_KVH * nb_max);
                p.ek    = dalloc<__nv_bfloat16>((size_t)MG_KVH * PH_CAP * MG_HD);
                p.ev    = dalloc<__nv_bfloat16>((size_t)MG_KVH * PH_CAP * MG_HD);
                p.ep    = dalloc<int>(PH_CAP);
                CUDA_CHECK(cudaMemset(p.mu, 0, (size_t)MG_KVH * MG_HD * sizeof(float)));
                CUDA_CHECK(cudaMemset(p.ep, 0xFF, (size_t)PH_CAP * sizeof(int)));
                ph_tree_gk[l] = dalloc<__nv_bfloat16>((size_t)MG_TREE_MAX * MG_KVH * MG_HD);
                ph_tree_gv[l] = dalloc<__nv_bfloat16>((size_t)MG_TREE_MAX * MG_KVH * MG_HD);
#else
                glb_k[l]  = dalloc<__nv_fp8_storage_t>((size_t)max_ctx * MG_KVH * MG_HD);
                glb_v[l]  = dalloc<__nv_fp8_storage_t>((size_t)max_ctx * MG_KVH * MG_HD);
                glb_ks[l] = dalloc<float>((size_t)max_ctx * MG_KVH);
                glb_vs[l] = dalloc<float>((size_t)max_ctx * MG_KVH);
                tree_gk[l]  = dalloc<__nv_fp8_storage_t>((size_t)MG_TREE_MAX * MG_KVDIM);
                tree_gv[l]  = dalloc<__nv_fp8_storage_t>((size_t)MG_TREE_MAX * MG_KVDIM);
                tree_gks[l] = dalloc<float>((size_t)MG_TREE_MAX * MG_KVH);
                tree_gvs[l] = dalloc<float>((size_t)MG_TREE_MAX * MG_KVH);
#endif
            } else {
                swa_k[l] = dalloc<__nv_bfloat16>((size_t)MG_SWA_RING * MG_KVDIM);
                swa_v[l] = dalloc<__nv_bfloat16>((size_t)MG_SWA_RING * MG_KVDIM);
                tree_sk[l] = dalloc<__nv_bfloat16>((size_t)MG_TREE_MAX * MG_KVDIM);
                tree_sv[l] = dalloc<__nv_bfloat16>((size_t)MG_TREE_MAX * MG_KVDIM);
            }
        }
        {
#ifdef MG_PHOTON_KV
            MgPhotonKvTable ht{};
            for (int l = 0; l < MG_LAYERS; ++l) {
                ht.swa_k[l] = swa_k[l]; ht.swa_v[l] = swa_v[l];
                ht.tree_sk[l] = tree_sk[l]; ht.tree_sv[l] = tree_sv[l];
                ht.tree_gk[l] = ph_tree_gk[l]; ht.tree_gv[l] = ph_tree_gv[l];
                ht.ph[l] = ph[l];
            }
            d_ph_tbl = dalloc<MgPhotonKvTable>(1);
            CUDA_CHECK(cudaMemcpy(d_ph_tbl, &ht, sizeof(MgPhotonKvTable), cudaMemcpyHostToDevice));
            int nb_max = (max_ctx + PH_BLK - 1) / PH_BLK;
            ws_qrot    = dalloc<float>((size_t)MAX_M * MG_QH * MG_HD);
            ws_qrot_bf16 = dalloc<__nv_bfloat16>((size_t)MAX_M * MG_QH * MG_HD);
            ws_qi8     = dalloc<int8_t>((size_t)MAX_M * MG_QH * MG_HD);
            ws_qsc     = dalloc<float>((size_t)MAX_M * MG_QH);
            ph_scores  = dalloc<float>((size_t)MG_KVH * nb_max);
            ph_sel_ids = dalloc<int>((size_t)MG_KVH * PH_MAX_SEL_BLK);
            pf_res_bf16  = dalloc<__nv_bfloat16>((size_t)PF_MAX_CHUNK * MG_HIDDEN);
            pf_d_bf16    = dalloc<__nv_bfloat16>((size_t)PF_MAX_CHUNK * 2 * MG_INTER);
            pf_ao_bf16   = dalloc<__nv_bfloat16>((size_t)PF_MAX_CHUNK * MG_QDIM);
            pf_qb        = dalloc<__nv_bfloat16>((size_t)PF_MAX_CHUNK * MG_QDIM);
            pf_qrot_bf16 = dalloc<__nv_bfloat16>((size_t)PF_MAX_CHUNK * MG_QH * MG_HD);
            pf_qi8       = dalloc<int8_t>((size_t)PF_MAX_CHUNK * MG_QH * MG_HD);
            pf_qsc       = dalloc<float>((size_t)PF_MAX_CHUNK * MG_QH);
            pf_attn_sp   = dalloc<float>((size_t)PF_SUB_CHUNK * MG_QH * 5 * MG_ATTN_STRIDE);
            pf_k8_l2     = dalloc<uint8_t>((size_t)MG_KVH * PF_PH_MAX_OK * MG_HD);
            pf_v8_l2     = dalloc<uint8_t>((size_t)MG_KVH * PF_PH_MAX_OK * MG_HD);
            pf_ks8_l2    = dalloc<float>((size_t)MG_KVH * PF_PH_MAX_OK);
            pf_vs8_l2    = dalloc<float>((size_t)MG_KVH * PF_PH_MAX_OK);
            pf_vmax_l2   = dalloc<float>(MG_KVH);
            pf_taps      = dalloc<float>((size_t)PF_TAPS_CAP * DF_MG_TAPS * MG_HIDDEN);
            pf_lt_b      = dalloc<uint8_t>((size_t)PF_MAX_CHUNK * (MG_HIDDEN / 2));
            pf_lt_bs     = dalloc<uint8_t>((size_t)(PF_MAX_CHUNK / 128) * (MG_HIDDEN / 64) * 512);
            pf_lt_b2     = dalloc<uint8_t>((size_t)PF_MAX_CHUNK * (MG_INTER / 2));
            pf_lt_bs2    = dalloc<uint8_t>((size_t)(PF_MAX_CHUNK / 128) * (MG_INTER / 64) * 512);
            pf_lt_ws     = dalloc<uint8_t>(pf_lt_ws_sz);
            pf_rs        = dalloc<float>(PF_MAX_CHUNK);
            pf_rs2       = dalloc<float>(PF_MAX_CHUNK);
            pf_in_toks   = dalloc<int>(PF_MAX_CHUNK);
            pf_sub_pos   = dalloc<int>(8);
            CUBLAS_CHECK(cublasLtCreate(&pf_lt));
#else
            MgTreeKvTable h_tbl{};
            for (int l = 0; l < MG_LAYERS; ++l) {
                h_tbl.swa_k[l] = swa_k[l]; h_tbl.swa_v[l] = swa_v[l];
                h_tbl.tree_sk[l] = tree_sk[l]; h_tbl.tree_sv[l] = tree_sv[l];
                h_tbl.glb_k[l] = glb_k[l]; h_tbl.glb_v[l] = glb_v[l];
                h_tbl.glb_ks[l] = glb_ks[l]; h_tbl.glb_vs[l] = glb_vs[l];
                h_tbl.tree_gk[l] = tree_gk[l]; h_tbl.tree_gv[l] = tree_gv[l];
                h_tbl.tree_gks[l] = tree_gks[l]; h_tbl.tree_gvs[l] = tree_gvs[l];
            }
            d_tree_kv = dalloc<MgTreeKvTable>(1);
            CUDA_CHECK(cudaMemcpy(d_tree_kv, &h_tbl, sizeof(MgTreeKvTable), cudaMemcpyHostToDevice));
#endif
        }

        ws_res = dalloc<float>((size_t)MAX_M * MG_HIDDEN);
        ws_n = dalloc<float>((size_t)MAX_M * MG_HIDDEN);
        ws_qkvg = dalloc<float>((size_t)MAX_M * MG_QKVG_DIM);
        ws_sk = dalloc<float>((size_t)8 * MAX_M * MG_QKVG_DIM);
        ws_qb = dalloc<__nv_bfloat16>((size_t)MAX_M * MG_QDIM);
        ws_attn_sp = dalloc<float>((size_t)MAX_M * MG_QH * MG_ATTN_SPLITS_MAX * MG_ATTN_STRIDE);
        ws_ao = dalloc<float>((size_t)MAX_M * MG_QDIM);
        ws_sub = dalloc<float>((size_t)MAX_M * MG_HIDDEN);
        ws_gu = dalloc<float>((size_t)MAX_M * MG_INTER);
        ws_logits = dalloc<float>((size_t)MAX_M * MG_VOCAB);
        ws_taps = dalloc<float>((size_t)MAX_M * DF_MG_TAPS * MG_HIDDEN);
        ws_taps_acc = dalloc<float>((size_t)MAX_M * DF_MG_TAPS * MG_HIDDEN);
        ws_xq = dalloc<uint2>((size_t)8 * (MG_INTER / 64) * 32);
        ws_xs = dalloc<uint32_t>((size_t)8 * (MG_INTER / 64) * 8);
        ws_rs = dalloc<float>(MAX_M);
        ws_xq2 = dalloc<uint2>((size_t)8 * (MG_INTER / 64) * 32);
        ws_xs2 = dalloc<uint32_t>((size_t)8 * (MG_INTER / 64) * 8);
        ws_rs2 = dalloc<float>(MAX_M);
        d_in_toks = dalloc<int>(MAX_M);
        d_out_ids = dalloc<int>(MAX_M);
        d_tree_depth = dalloc<int>(MAX_M);
        d_tree_mask = dalloc<uint64_t>(MAX_M);
        d_path_nodes = dalloc<int>(MAX_M);
        d_lk_toks = dalloc<int>(MAX_M);
        d_lk_len = dalloc<int>(1);
        d_tree_out = dalloc<MgDraftTree>(1);
        d_pos0 = dalloc<int>(1);
        d_anchor = dalloc<int>(1);

        if (!asst_dir.empty()) {
            const uint8_t* lmq = st.ptr("lm_head.weight");
            const uint8_t* lms = st.ptr("lm_head.weight_scale");
            float lms2 = st.read_f32_scalar("lm_head.weight_scale_2");
            if (!df.load(asst_dir, use_shortlist ? shortlist_bin : nullptr, lmq, lms, lms2, stream)) return false;
        }

#ifdef MG_PHOTON_KV
        if (ph_top_blk > PF_PH_TOP_MAX) {
            fprintf(stderr, "[MgEngine-PHOTON] Clamping photon_top_blocks from %d to max supported %d\n", ph_top_blk, PF_PH_TOP_MAX);
            ph_top_blk = PF_PH_TOP_MAX;
        }
        if (ph_top_blk < 0) ph_top_blk = 0;
#endif

        double secs = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
#ifdef MG_PHOTON_KV
        printf("[MgEngine-PHOTON] Loaded 52L Fused NVFP4 + DFlash2 + TQ4K/TQ3V (ctx=%d, top_blk=%d, min_blk=%d) in %.2fs | VRAM used=%.2f GiB, free=%.2f GiB\n",
               max_ctx, ph_top_blk, ph_min_sparse_blk, secs,
               (total_b - free_b) / (1024.0 * 1024.0 * 1024.0), free_b / (1024.0 * 1024.0 * 1024.0));
#else
        printf("[MgEngine-v2] Loaded 52L Fused NVFP4 + DFlash2 (ctx=%d) in %.2fs | VRAM used=%.2f GiB, free=%.2f GiB\n",
               max_ctx, secs, (total_b - free_b) / (1024.0 * 1024.0 * 1024.0), free_b / (1024.0 * 1024.0 * 1024.0));
#endif
        return true;
    }

#ifdef MG_PHOTON_KV
    template <bool IS_TREE>
    void launch_photon_global_attn(int l, int M, cudaStream_t s) {
        int m_tiles8 = (M + 7) >> 3;
        mg_photon_score_blocks_v2_kernel<<<dim3(MG_KVH, 84), 256, 0, s>>>(
            ph[l], ws_qi8, ws_qsc, d_pos0, ph_scores, M, ph_top_blk, ph_min_sparse_blk);
        mg_photon_select_blocks_kernel<<<MG_KVH, 256, 0, s>>>(
            ph[l], ph_scores, d_pos0, ph_sel_ids, M, ph_top_blk, ph_min_sparse_blk);
        if constexpr (IS_TREE) {
            if (M >= 32) {
                int mt16 = (M + 15) >> 4;
                auto run_tc = [&](auto sp_tag) {
                    constexpr int SP = decltype(sp_tag)::value;
                    mg_attn_photon_tc_split_tree_m16_kernel<SP><<<dim3(SP, MG_KVH, mt16), 512, 0, s>>>(
                        ws_qrot_bf16, ph[l], ph_tree_gk[l], ph_tree_gv[l],
                        d_pos0, d_tree_depth, d_tree_mask, ph_sel_ids, ws_attn_sp,
                        M, ph_top_blk, ph_min_sparse_blk);
                    mg_attn_merge_gate_photon_sk_kernel<SP, 4><<<dim3(M, MG_QH), 32, 0, s>>>(
                        ws_attn_sp, ws_sk, ws_ao, M);
                };
                if (M == 32)      run_tc(std::integral_constant<int, 42>{});
                else if (M == 48) run_tc(std::integral_constant<int, 28>{});
                else              run_tc(std::integral_constant<int, 21>{});
                return;
            }
        }
        auto run_sp = [&](auto sp_tag) {
            constexpr int SP = decltype(sp_tag)::value;
            mg_attn_photon_split_kernel<IS_TREE, SP><<<dim3(SP, MG_KVH * 4, m_tiles8), 256, 0, s>>>(
                ws_qrot, ph[l], ph_tree_gk[l], ph_tree_gv[l],
                d_pos0, d_tree_depth, d_tree_mask, ph_sel_ids, ws_attn_sp,
                M, ph_top_blk, ph_min_sparse_blk);
            mg_attn_merge_gate_photon_sk_kernel<SP, 4><<<dim3(M, MG_QH), 32, 0, s>>>(
                ws_attn_sp, ws_sk, ws_ao, M);
        };
        if (M <= 8)       run_sp(std::integral_constant<int, 20>{});
        else if (M <= 16) run_sp(std::integral_constant<int, 10>{});
        else if (M <= 32) run_sp(std::integral_constant<int, 5>{});
        else if (M <= 48) run_sp(std::integral_constant<int, 3>{});
        else              run_sp(std::integral_constant<int, 2>{});
    }
#endif

    template <int SPLITS>
    void emit_forward_impl(int M, bool compute_logits, bool capture_taps, cudaStream_t s,
                           const float* img_embs = nullptr, int n_img_toks = 0, int* d_img_cursor = nullptr) {
        int tb = (M <= 8) ? 1 : ((M <= 16) ? 2 : 4);
        int M_pad = tb * 8;
        int m_tiles = (M + 7) >> 3;
        (void)m_tiles;

        embed_nvfp4_lookup_kernel<<<M, 256, 0, s>>>(
            d_in_toks, emb_q, emb_s, emb_scale_2, ws_res, MG_HIDDEN, 1, MG_RMS_EPS, nullptr, 0.0f);
        if (img_embs && n_img_toks > 0 && d_img_cursor) {
            mg_inject_vision_rows_kernel<<<M, 256, 0, s>>>(ws_res, d_in_toks, img_embs, 0, n_img_toks, M, MG_HIDDEN, d_img_cursor);
        }

        for (int l = 0; l < MG_LAYERS; ++l) {
            auto& lw = layers[l];
            if (l == 0) {
                rmsnorm_quant_512_kernel<true><<<M_pad, 512, 0, s>>>(ws_res, lw.input_ln, ws_xq, ws_xs, ws_rs, M, MG_HIDDEN, MG_RMS_EPS);
            } else {
                post_norm_add_prenorm_quant_sk_reg_kernel<false, 4, 1024><<<M_pad, 1024, 0, s>>>(
                    ws_sk, layers[l - 1].post_ffn_ln, lw.input_ln, ws_res,
                    ws_xq, ws_xs, ws_rs, 0.0f, M, MG_HIDDEN, MG_POST_EPS, MG_RMS_EPS,
                    nullptr, 0.0f, 0.0f);
                if (tap_dump_dev) {
                    for (int ti = 0; ti < tap_dump_n; ++ti) {
                        if (l - 1 == tap_dump_layers[ti])
                            CUDA_CHECK(cudaMemcpyAsync(tap_dump_dev + (size_t)ti * MG_HIDDEN, ws_res + (size_t)(M - 1) * MG_HIDDEN, MG_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, s));
                    }
                }
                if (capture_taps) {
                    for (int ti = 0; ti < DF_MG_TAPS; ++ti) {
                        if (l - 1 == df.tap_ids[ti] + tap_offset)
                            mg_capture_tap_kernel<<<dim3((MG_HIDDEN + 255) / 256, M), 256, 0, s>>>(ws_res, ws_taps, M, MG_HIDDEN, ti);
                    }
                }
            }

            // ONE fused Q+K+V+Gate MMA pass (SK=4, W=4)
#ifdef MG_PHOTON_KV
            launch_nvfp4_splitk4_auto(lw.qkvg, lw.qkvg_s2, true, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#else
            launch_nvfp4_splitk4_noreduce(lw.qkvg, lw.qkvg_s2, true, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#endif

            if (lw.is_global) {
#ifdef MG_PHOTON_KV
                mg_photon_init_mu_kernel<4><<<MG_KVH, 32, 0, s>>>(ws_sk, d_pos0, ph[l], ph_use_mu ? M : -1);
                mg_qk_norm_nope_photon_sk_kernel<4, false><<<dim3(M, 36), 32, 0, s>>>(
                    ws_sk, d_pos0, ws_qrot, ws_qi8, ws_qsc, ph[l], nullptr, nullptr, M);
                int max_blk_touch = (M + PH_BLK - 2) / PH_BLK + 2;
                mg_photon_update_blk_mean_kernel<<<dim3(MG_KVH, max_blk_touch), 32, 0, s>>>(ph[l], d_pos0, M);
                launch_photon_global_attn<false>(l, M, s);
#else
                mg_qk_norm_nope_write_global_fp8_sk_kernel<4><<<dim3(M, 36), 64, 0, s>>>(
                    ws_sk, d_pos0, ws_qb, glb_k[l], glb_v[l], glb_ks[l], glb_vs[l], M);
                if constexpr (SPLITS <= 8) {
                    mg_attn_1cta_gate_sk_kernel<true, 4, 2, 16><<<dim3(M, MG_QH / 2), 512, 0, s>>>(
                        ws_qb, nullptr, nullptr, glb_k[l], glb_v[l], glb_ks[l], glb_vs[l], ws_sk, d_pos0, ws_ao, M);
                } else {
                    mg_attn_tc_split_kernel<true, SPLITS><<<dim3(SPLITS, MG_KVH, m_tiles), 256, 0, s>>>(
                        ws_qb, nullptr, nullptr, glb_k[l], glb_v[l], glb_ks[l], glb_vs[l], d_pos0, ws_attn_sp, M);
                    mg_attn_merge_gate_sk_kernel<SPLITS, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                }
#endif
            } else {
                mg_qk_norm_rope_write_swa_sk_kernel<4><<<dim3(M, 36), 64, 0, s>>>(
                    ws_sk, d_pos0, ws_qb, swa_k[l], swa_v[l], M);
                if constexpr (SPLITS <= 8) {
                    mg_attn_1cta_gate_sk_kernel<false, 4, 2, 16><<<dim3(M, MG_QH / 2), 512, 0, s>>>(
                        ws_qb, swa_k[l], swa_v[l], nullptr, nullptr, nullptr, nullptr, ws_sk, d_pos0, ws_ao, M);
                } else {
                    mg_attn_tc_split_kernel<false, SPLITS><<<dim3(SPLITS, MG_KVH, m_tiles), 256, 0, s>>>(
                        ws_qb, swa_k[l], swa_v[l], nullptr, nullptr, nullptr, nullptr, d_pos0, ws_attn_sp, M);
                    mg_attn_merge_gate_sk_kernel<SPLITS, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                }
            }

            // O proj (SK=4, W=4, NO reduce kernel!)
            quant_act_512_kernel<<<M_pad, 512, 0, s>>>(ws_ao, ws_xq, ws_xs, ws_rs, 0.0f, M, MG_QDIM);
            float4 z4 = {0, 0, 0, 0};
#ifdef MG_PHOTON_KV
            launch_nvfp4_splitk4_auto(lw.o, z4, false, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#else
            launch_nvfp4_splitk4_noreduce(lw.o, z4, false, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#endif

            // SUPER-FUSED 512-thread: SK4 reduce + post_attn_norm + add + pre_ffn_norm + static NVFP4 quant!
            post_norm_add_prenorm_quant_sk_reg_kernel<true, 4, 1024><<<M_pad, 1024, 0, s>>>(
                ws_sk, lw.post_attn_ln, lw.pre_ffn_ln, ws_res,
                ws_xq, ws_xs, ws_rs, lw.mlp_in_scale, M, MG_HIDDEN, MG_POST_EPS, MG_RMS_EPS,
                nullptr, 0.0f, 0.0f);

            // SUPER-FUSED: Gate+Up+SwiGLU + DIRECT static NVFP4 quant (W=2 -> 1,562 GB/s!)
#ifdef MG_PHOTON_KV
            launch_nvfp4_swiglu_quant_auto(lw.mlp_gu, lw.mlp_gate_s2, lw.mlp_up_s2, lw.mlp_down.input_scale,
                                           ws_xq, ws_xs, ws_rs, ws_xq2, ws_xs2, ws_rs2, MG_INTER, M, tb, s);

            // Down proj (SK=4, W=2, NO reduce kernel!)
            launch_nvfp4_splitk4_auto(lw.mlp_down, z4, false, ws_xq2, ws_xs2, ws_rs2, ws_sk, M, tb, s);
#else
            launch_nvfp4_swiglu_quant(lw.mlp_gu, lw.mlp_gate_s2, lw.mlp_up_s2, lw.mlp_down.input_scale,
                                      ws_xq, ws_xs, ws_rs, ws_xq2, ws_xs2, ws_rs2, MG_INTER, M, tb, s);

            // Down proj (SK=4, W=2, NO reduce kernel!)
            launch_nvfp4_splitk4_noreduce(lw.mlp_down, z4, false, ws_xq2, ws_xs2, ws_rs2, ws_sk, M, tb, s);
#endif
        }

        post_norm_add_sk_kernel<4><<<M, 512, 0, s>>>(ws_sk, layers[MG_LAYERS - 1].post_ffn_ln, ws_res, M, MG_HIDDEN, MG_POST_EPS,
                                                      nullptr, 0.0f, 0.0f);
        if (tap_dump_dev) {
            for (int ti = 0; ti < tap_dump_n; ++ti) {
                if (MG_LAYERS - 1 == tap_dump_layers[ti])
                    CUDA_CHECK(cudaMemcpyAsync(tap_dump_dev + (size_t)ti * MG_HIDDEN, ws_res + (size_t)(M - 1) * MG_HIDDEN, MG_HIDDEN * sizeof(float), cudaMemcpyDeviceToDevice, s));
            }
        }
        if (capture_taps) {
            for (int ti = 0; ti < DF_MG_TAPS; ++ti) {
                if (MG_LAYERS - 1 == df.tap_ids[ti] + tap_offset)
                    mg_capture_tap_kernel<<<dim3((MG_HIDDEN + 255) / 256, M), 256, 0, s>>>(ws_res, ws_taps, M, MG_HIDDEN, ti);
            }
        }
        if (compute_logits) {
            rmsnorm_quant_512_kernel<false><<<M_pad, 512, 0, s>>>(ws_res, final_norm, ws_xq, ws_xs, ws_rs, M, MG_HIDDEN, MG_RMS_EPS);
            launch_nvfp4_mma(lm_head, ws_xq, ws_xs, ws_rs, ws_logits, M, tb, s);
            // softcap(20*tanh(x*0.196/20)) is strictly monotonic -> SKIP completely for target greedy argmax!
            mg_argmax_rows_kernel<<<M, 256, 0, s>>>(ws_logits, d_out_ids, MG_VOCAB);
        }
    }

    void run_forward_vis(int M, int pos0, const int* h_toks, int* h_out_ids, bool compute_logits, bool capture_taps,
                         const float* d_img_embs, int n_img_toks, int* d_img_cursor) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_in_toks, h_toks, (size_t)M * 4, cudaMemcpyHostToDevice, stream));
        if (pos0 < 1024) emit_forward_impl<8>(M, compute_logits, capture_taps, stream, d_img_embs, n_img_toks, d_img_cursor);
        else emit_forward_impl<32>(M, compute_logits, capture_taps, stream, d_img_embs, n_img_toks, d_img_cursor);
        if (compute_logits && h_out_ids)
            CUDA_CHECK(cudaMemcpyAsync(h_out_ids, d_out_ids, (size_t)M * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void run_forward(int M, int pos0, const int* h_toks, int* h_out_ids, bool compute_logits = true, bool capture_taps = true) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_in_toks, h_toks, (size_t)M * 4, cudaMemcpyHostToDevice, stream));
        bool short_ctx = (pos0 < 1024);
        if (use_graphs && compute_logits && (capture_taps || M == 1) && (M == 1 || M == 16 || M == 32)) {
            auto& g  = short_ctx ? g_fwd_s[M]  : g_fwd_l[M];
            auto& ge = short_ctx ? ge_fwd_s[M] : ge_fwd_l[M];
            if (!ge) {
                if (short_ctx) emit_forward_impl<8>(M, true, true, stream);
                else emit_forward_impl<32>(M, true, true, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_in_toks, h_toks, (size_t)M * 4, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                if (short_ctx) emit_forward_impl<8>(M, true, true, stream);
                else emit_forward_impl<32>(M, true, true, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(ge, stream));
        } else {
            if (short_ctx) emit_forward_impl<8>(M, compute_logits, capture_taps, stream);
            else emit_forward_impl<32>(M, compute_logits, capture_taps, stream);
        }
        if (compute_logits && h_out_ids)
            CUDA_CHECK(cudaMemcpyAsync(h_out_ids, d_out_ids, (size_t)M * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

#ifdef MG_PHOTON_KV
    // Ultra-fast v6 ZERO-UNPACK cuBLASLt NVFP4 prefill (M=2048/1024/512; 64MB ws) + 1-shot fused FP8 E4M3 v6 (SWA+PHOTON!) + BF16 res/ao!
    void run_prefill_lt(int M, int pos0, const int* h_toks, bool capture_taps, int ingest_from_local, bool compute_logits, int* h_out_last_id, int n_valid = -1) {
        // Rows [n_valid, M) are causal padding: never committed to SWA ring / edge ring / block means / draft taps
        if (n_valid < 0) n_valid = M;
        cudaStream_t s = stream;
        int m_slot = (M == 128) ? 6 : (M == 256) ? 7 : (M == 384) ? 8 : (M == 2688) ? 5 : ((M == 2560) ? 4 : ((M == 2048) ? 3 : ((M == 1280) ? 2 : ((M == 1024) ? 1 : 0))));
        int n_sub = std::max(1, M / PF_SUB_CHUNK);
        int h_sub[8] = {};
        for (int sc = 0; sc < n_sub; ++sc) h_sub[sc] = pos0 + sc * PF_SUB_CHUNK;
        CUDA_CHECK(cudaMemcpyAsync(pf_sub_pos, h_sub, (size_t)n_sub * 4, cudaMemcpyHostToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(pf_in_toks, h_toks, (size_t)M * 4, cudaMemcpyHostToDevice, s));

        if (!pf_plans[m_slot][0].ready) {
            auto& l0 = layers[0];
            pf_init_lt_plan(pf_plans[m_slot][0], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, MG_QKVG_DIM, MG_HIDDEN, M, l0.qkvg.w_rm,     l0.qkvg.w_sf,     pf_lt_b,  pf_lt_bs,  pf_d_bf16);
            pf_init_lt_plan(pf_plans[m_slot][1], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, MG_HIDDEN,   MG_QDIM,   M, l0.o.w_rm,        l0.o.w_sf,        pf_lt_b,  pf_lt_bs,  pf_d_bf16);
            pf_init_lt_plan(pf_plans[m_slot][2], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, 2*MG_INTER,  MG_HIDDEN, M, l0.mlp_gu.w_rm,   l0.mlp_gu.w_sf,   pf_lt_b,  pf_lt_bs,  pf_d_bf16);
            pf_init_lt_plan(pf_plans[m_slot][3], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, MG_HIDDEN,   MG_INTER,  M, l0.mlp_down.w_rm, l0.mlp_down.w_sf, pf_lt_b2, pf_lt_bs2, pf_d_bf16);
        }

        const int tap_base = std::max(0, M - PF_TAPS_CAP);
        const int tap_rows = M - tap_base;

        pf_embed_nvfp4_lookup_bf16_kernel<<<M, 256, 0, s>>>(
            pf_in_toks, emb_q, emb_s, emb_scale_2, pf_res_bf16, MG_HIDDEN, MG_RMS_EPS, nullptr, 0.0f);

        for (int l = 0; l < MG_LAYERS; ++l) {
            auto& lw = layers[l];
            if (l == 0) {
                pf_rmsnorm_quant_bf16_res_lt_kernel<<<M, 512, 0, s>>>(pf_res_bf16, lw.input_ln, pf_lt_b, pf_lt_bs, pf_rs, M, MG_HIDDEN, MG_RMS_EPS);
            } else {
                pf_post_norm_add_prenorm_quant_bf16_res_lt_kernel<false><<<M, 1024, 0, s>>>(
                    pf_d_bf16, pf_rs2, layers[l - 1].mlp_down.scale_2,
                    layers[l - 1].post_ffn_ln, lw.input_ln, pf_res_bf16,
                    pf_lt_b, pf_lt_bs, pf_rs, 0.0f, M, MG_HIDDEN, MG_POST_EPS, MG_RMS_EPS,
                    nullptr, 0.0f, 0.0f);
                if (capture_taps) {
                    for (int ti = 0; ti < DF_MG_TAPS; ++ti) {
                        if (l - 1 == df.tap_ids[ti] + tap_offset)
                            pf_capture_tap_bf16_kernel<<<dim3((MG_HIDDEN + 255) / 256, tap_rows), 256, 0, s>>>(
                                pf_res_bf16 + (size_t)tap_base * MG_HIDDEN, pf_taps, tap_rows, MG_HIDDEN, DF_MG_TAPS, ti);
                    }
                }
            }

            pf_run_lt_gemm(pf_plans[m_slot][0], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, lw.qkvg.w_rm, lw.qkvg.w_sf, pf_lt_b, pf_lt_bs, pf_d_bf16);

            if (lw.is_global) {
                pf_photon_init_mu_bf16_kernel<<<MG_KVH, 32, 0, s>>>(pf_d_bf16, pf_rs, lw.qkvg_s2.y, pf_sub_pos, ph[l], ph_use_mu ? n_valid : -1);
                {
                    // 1-shot PHOTON prefill: fused score/select/dequant + in-warp FWHT-128 + gate + BF16 ao
                    int max_blk_touch = (n_valid + PH_BLK - 2) / PH_BLK + 2;
                    pf_qk_norm_nope_photon_bf16_kernel<<<dim3(M, 36), 32, 0, s>>>(
                        pf_d_bf16, pf_rs, lw.qkvg_s2, pf_sub_pos, pf_qrot_bf16, pf_qi8, pf_qsc, ph[l], M, n_valid);
                    mg_photon_update_blk_mean_kernel<<<dim3(MG_KVH, max_blk_touch), 32, 0, s>>>(ph[l], pf_sub_pos, n_valid);
                    mg_photon_score_blocks_prefill_kernel<<<dim3(MG_KVH, 84), 256, 0, s>>>(
                        ph[l], pf_qi8, pf_qsc, pf_sub_pos, ph_scores, n_valid, ph_top_blk, ph_min_sparse_blk);
                    mg_photon_select_blocks_prefill_kernel<<<MG_KVH, 256, 0, s>>>(
                        ph[l], ph_scores, pf_sub_pos, ph_sel_ids, ph_top_blk, ph_min_sparse_blk);
                    int vis_end = pos0 + M;
                    int n_blocks = (vis_end + PH_BLK - 1) / PH_BLK;
                    int b_hist_end = pos0 / PH_BLK;
                    bool sp = (ph_top_blk > 0) && (b_hist_end > ph_min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + ph_top_blk);
                    int nb_tot = std::min(PF_PH_MAX_BLK, (sp ? (PH_SINK_BLK + ph_top_blk + PH_RECENT_BLK) : b_hist_end) + (n_blocks - b_hist_end));
                    CUDA_CHECK(cudaMemsetAsync(pf_vmax_l2, 0, MG_KVH * 4, s));
                    pf_dq_photon_e4m3_kernel<<<dim3(nb_tot, MG_KVH), 256, 0, s>>>(
                        ph[l], pf_sub_pos, ph_sel_ids, pf_k8_l2, pf_v8_l2, pf_ks8_l2, pf_vs8_l2, pf_vmax_l2,
                        M, ph_top_blk, ph_min_sparse_blk, PF_PH_MAX_OK, n_valid);
                    pf_attn_e4m3_v6_fused_kernel<false, 32, 16, true><<<dim3(1, MG_KVH, M >> 4), 512, 0, s>>>(
                        pf_qrot_bf16, pf_k8_l2, pf_v8_l2, pf_ks8_l2, pf_vs8_l2, pf_vmax_l2,
                        pf_sub_pos, pf_d_bf16, pf_rs, lw.qkvg_s2.w, pf_ao_bf16,
                        M, ph_top_blk, ph_min_sparse_blk, PF_PH_MAX_OK);
                }
            } else {
                // 100%-causal 1-shot SWA: zero ring-overwrite + zero pf_attn_sp + fused gate + direct BF16 ao!
                CUDA_CHECK(cudaMemsetAsync(pf_vmax_l2, 0, MG_KVH * 4, s));
                if (pos0 > 0) {
                    int n_hist_blks = (std::min(pos0, MG_SWA_WIN - 1) + 15) >> 4;
                    pf_quant_swa_e4m3_hist_kernel<<<dim3(n_hist_blks, MG_KVH), 256, 0, s>>>(
                        swa_k[l], swa_v[l], pf_sub_pos, pf_k8_l2, pf_v8_l2, pf_ks8_l2, pf_vs8_l2, pf_vmax_l2, PF_SWA_MAX_OK);
                }
                pf_qk_norm_rope_write_swa_bf16_e4m3_kernel<<<dim3(M, 36), 64, 0, s>>>(
                    pf_d_bf16, pf_rs, lw.qkvg_s2, pf_sub_pos,
                    pf_qb, swa_k[l], swa_v[l], pf_k8_l2, pf_v8_l2, pf_ks8_l2, pf_vs8_l2, pf_vmax_l2, M, PF_SWA_MAX_OK, n_valid);
                pf_attn_e4m3_v6_fused_kernel<true, 32, 16, false><<<dim3(1, MG_KVH, M >> 4), 512, 0, s>>>(
                    pf_qb, pf_k8_l2, pf_v8_l2, pf_ks8_l2, pf_vs8_l2, pf_vmax_l2,
                    pf_sub_pos, pf_d_bf16, pf_rs, lw.qkvg_s2.w, pf_ao_bf16, M, 0, 0, PF_SWA_MAX_OK);
            }

            pf_quant_act_bf16_lt_kernel<<<M, 512, 0, s>>>(pf_ao_bf16, pf_lt_b, pf_lt_bs, pf_rs, M, MG_QDIM);
            pf_run_lt_gemm(pf_plans[m_slot][1], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, lw.o.w_rm, lw.o.w_sf, pf_lt_b, pf_lt_bs, pf_d_bf16);

            pf_post_norm_add_prenorm_quant_bf16_res_lt_kernel<true><<<M, 1024, 0, s>>>(
                pf_d_bf16, pf_rs, lw.o.scale_2, lw.post_attn_ln, lw.pre_ffn_ln, pf_res_bf16,
                pf_lt_b, pf_lt_bs, pf_rs, lw.mlp_in_scale, M, MG_HIDDEN, MG_POST_EPS, MG_RMS_EPS,
                nullptr, 0.0f, 0.0f);

            pf_run_lt_gemm(pf_plans[m_slot][2], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, lw.mlp_gu.w_rm, lw.mlp_gu.w_sf, pf_lt_b, pf_lt_bs, pf_d_bf16);

            pf_swiglu_quant_bf16_lt_kernel<<<dim3(MG_INTER / 512, M), 128, 0, s>>>(
                pf_d_bf16, pf_rs, lw.mlp_gate_s2, lw.mlp_up_s2, lw.mlp_down.input_scale,
                pf_lt_b2, pf_lt_bs2, pf_rs2, MG_INTER, M);

            pf_run_lt_gemm(pf_plans[m_slot][3], pf_lt, pf_lt_ws, pf_lt_ws_sz, s, lw.mlp_down.w_rm, lw.mlp_down.w_sf, pf_lt_b2, pf_lt_bs2, pf_d_bf16);
        }

        pf_post_norm_add_bf16_res_lt_kernel<<<M, 512, 0, s>>>(
            pf_d_bf16, pf_rs2, layers[MG_LAYERS - 1].mlp_down.scale_2, layers[MG_LAYERS - 1].post_ffn_ln,
            pf_res_bf16, M, MG_HIDDEN, MG_POST_EPS,
            nullptr, 0.0f, 0.0f);
        if (capture_taps) {
            for (int ti = 0; ti < DF_MG_TAPS; ++ti) {
                if (MG_LAYERS - 1 == df.tap_ids[ti] + tap_offset)
                    pf_capture_tap_bf16_kernel<<<dim3((MG_HIDDEN + 255) / 256, tap_rows), 256, 0, s>>>(
                        pf_res_bf16 + (size_t)tap_base * MG_HIDDEN, pf_taps, tap_rows, MG_HIDDEN, DF_MG_TAPS, ti);
            }
            const size_t taps_dim = (size_t)DF_MG_TAPS * MG_HIDDEN;
            for (int sub = std::max(tap_base, ingest_from_local); sub < n_valid; sub += 32) {
                int cnt = std::min(32, n_valid - sub);
                int sub_pos = pos0 + sub;
                CUDA_CHECK(cudaMemcpyAsync(d_pos0, &sub_pos, 4, cudaMemcpyHostToDevice, s));
                df.ingest_context_taps(pf_taps + (size_t)(sub - tap_base) * taps_dim, cnt, d_pos0, s);
            }
        }
        if (compute_logits) {
            pf_bf16_row_to_f32_kernel<<<(MG_HIDDEN + 255) / 256, 256, 0, s>>>(pf_res_bf16 + (size_t)(n_valid - 1) * MG_HIDDEN, ws_res, MG_HIDDEN);
            rmsnorm_quant_512_kernel<false><<<8, 512, 0, s>>>(ws_res, final_norm, ws_xq, ws_xs, ws_rs, 1, MG_HIDDEN, MG_RMS_EPS);
            launch_nvfp4_mma(lm_head, ws_xq, ws_xs, ws_rs, ws_logits, 1, 1, s);
            mg_argmax_rows_kernel<<<1, 256, 0, s>>>(ws_logits, d_out_ids, MG_VOCAB);
            if (h_out_last_id)
                CUDA_CHECK(cudaMemcpyAsync(h_out_last_id, d_out_ids, 4, cudaMemcpyDeviceToHost, s));
        }
        CUDA_CHECK(cudaStreamSynchronize(s));
    }
    void run_prefill_512(int pos0, const int* h_toks, bool capture_taps, int ingest_from_local, bool compute_logits, int* h_out_last_id) {
        run_prefill_lt(512, pos0, h_toks, capture_taps, ingest_from_local, compute_logits, h_out_last_id);
    }
#endif

    void emit_forward_tree_impl_s(int M, int splits_mode, cudaStream_t s) {
        if (splits_mode <= 8) emit_forward_tree_impl<8>(M, s);
        else emit_forward_tree_impl<32>(M, s);
    }

    template <int SPLITS>
    void emit_forward_tree_impl(int M, cudaStream_t s) {
        int tb = (M <= 8) ? 1 : ((M <= 16) ? 2 : ((M <= 32) ? 4 : ((M <= 48) ? 6 : 8)));
        int M_pad = tb * 8;
        int m_tiles = (M + 7) >> 3;
        (void)m_tiles;

        embed_nvfp4_lookup_kernel<<<M, 256, 0, s>>>(
            d_in_toks, emb_q, emb_s, emb_scale_2, ws_res, MG_HIDDEN, 1, MG_RMS_EPS, nullptr, 0.0f);

        for (int l = 0; l < MG_LAYERS; ++l) {
            auto& lw = layers[l];
            if (l == 0) {
                rmsnorm_quant_512_kernel<true><<<M_pad, 512, 0, s>>>(ws_res, lw.input_ln, ws_xq, ws_xs, ws_rs, M, MG_HIDDEN, MG_RMS_EPS);
            } else {
                post_norm_add_prenorm_quant_sk_reg_kernel<false, 4, 1024><<<M_pad, 1024, 0, s>>>(
                    ws_sk, layers[l - 1].post_ffn_ln, lw.input_ln, ws_res,
                    ws_xq, ws_xs, ws_rs, 0.0f, M, MG_HIDDEN, MG_POST_EPS, MG_RMS_EPS,
                    nullptr, 0.0f, 0.0f);
                for (int ti = 0; ti < DF_MG_TAPS; ++ti) {
                    if (l - 1 == df.tap_ids[ti] + tap_offset)
                        mg_capture_tap_kernel<<<dim3((MG_HIDDEN + 255) / 256, M), 256, 0, s>>>(ws_res, ws_taps, M, MG_HIDDEN, ti);
                }
            }

#ifdef MG_PHOTON_KV
            launch_nvfp4_splitk4_auto(lw.qkvg, lw.qkvg_s2, true, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#else
            launch_nvfp4_splitk4_noreduce(lw.qkvg, lw.qkvg_s2, true, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#endif

            if (lw.is_global) {
#ifdef MG_PHOTON_KV
                mg_qk_norm_nope_photon_sk_kernel<4, true><<<dim3(M, 36), 32, 0, s>>>(
                    ws_sk, d_pos0, ws_qrot, ws_qi8, ws_qsc, ph[l], ph_tree_gk[l], ph_tree_gv[l], M, ws_qrot_bf16);
                launch_photon_global_attn<true>(l, M, s);
#else
                mg_qk_norm_nope_write_global_fp8_tree_kernel<4><<<dim3(M, 36), 64, 0, s>>>(
                    ws_sk, ws_qb, tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l], M);
                if constexpr (SPLITS <= 8) {
                    if (M >= 32) {
                        mg_attn_tc_1cta_gate_tree_kernel<true, 4><<<dim3(M, MG_KVH), 128, 0, s>>>(
                            ws_qb, nullptr, nullptr, nullptr, nullptr,
                            glb_k[l], glb_v[l], glb_ks[l], glb_vs[l],
                            tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l],
                            ws_sk, d_pos0, d_tree_depth, d_tree_mask, ws_ao, M);
                    } else {
                        mg_attn_1cta_gate_tree_kernel<true, 4, 4, 16><<<dim3(M, MG_QH / 4), 512, 0, s>>>(
                            ws_qb, nullptr, nullptr, nullptr, nullptr,
                            glb_k[l], glb_v[l], glb_ks[l], glb_vs[l],
                            tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l],
                            ws_sk, d_pos0, d_tree_depth, d_tree_mask, ws_ao, M);
                    }
                } else {
                    if (M >= 32) {
                        int mt16 = (M + 15) >> 4;
                        // Exact 1-wave RTX 5090 SM packing (170 SMs, MG_KVH=2):
                        // M=32 (mt16=2): 42*2*2 = 168 CTAs | M=48 (mt16=3): 28*2*3 = 168 CTAs | M=64 (mt16=4): 21*2*4 = 168 CTAs!
                        if (M == 32) {
                            mg_attn_tc_split_tree_m16_kernel<true, 42><<<dim3(42, MG_KVH, mt16), 512, 0, s>>>(
                                ws_qb, nullptr, nullptr, nullptr, nullptr,
                                glb_k[l], glb_v[l], glb_ks[l], glb_vs[l],
                                tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l],
                                d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                            mg_attn_merge_gate_sk_kernel<42, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                        } else if (M == 48) {
                            mg_attn_tc_split_tree_m16_kernel<true, 28><<<dim3(28, MG_KVH, mt16), 512, 0, s>>>(
                                ws_qb, nullptr, nullptr, nullptr, nullptr,
                                glb_k[l], glb_v[l], glb_ks[l], glb_vs[l],
                                tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l],
                                d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                            mg_attn_merge_gate_sk_kernel<28, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                        } else {
                            mg_attn_tc_split_tree_m16_kernel<true, 21><<<dim3(21, MG_KVH, mt16), 512, 0, s>>>(
                                ws_qb, nullptr, nullptr, nullptr, nullptr,
                                glb_k[l], glb_v[l], glb_ks[l], glb_vs[l],
                                tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l],
                                d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                            mg_attn_merge_gate_sk_kernel<21, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                        }
                    } else {
                        mg_attn_tc_split_tree_kernel<true, SPLITS><<<dim3(SPLITS, MG_KVH, m_tiles), 256, 0, s>>>(
                            ws_qb, nullptr, nullptr, nullptr, nullptr,
                            glb_k[l], glb_v[l], glb_ks[l], glb_vs[l],
                            tree_gk[l], tree_gv[l], tree_gks[l], tree_gvs[l],
                            d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                        mg_attn_merge_gate_sk_kernel<SPLITS, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                    }
                }
#endif
            } else {
                mg_qk_norm_rope_write_swa_tree_kernel<4><<<dim3(M, 36), 64, 0, s>>>(
                    ws_sk, d_pos0, d_tree_depth, ws_qb, tree_sk[l], tree_sv[l], M);
                if constexpr (SPLITS <= 8) {
                    if (M >= 32) {
                        mg_attn_tc_1cta_gate_tree_kernel<false, 4><<<dim3(M, MG_KVH), 128, 0, s>>>(
                            ws_qb, swa_k[l], swa_v[l], tree_sk[l], tree_sv[l],
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            ws_sk, d_pos0, d_tree_depth, d_tree_mask, ws_ao, M);
                    } else {
                        mg_attn_1cta_gate_tree_kernel<false, 4, 4, 16><<<dim3(M, MG_QH / 4), 512, 0, s>>>(
                            ws_qb, swa_k[l], swa_v[l], tree_sk[l], tree_sv[l],
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            ws_sk, d_pos0, d_tree_depth, d_tree_mask, ws_ao, M);
                    }
                } else {
                    if (M >= 32) {
                        int mt16 = (M + 15) >> 4;
                        if (M == 32) {
                            mg_attn_tc_split_tree_m16_kernel<false, 42><<<dim3(42, MG_KVH, mt16), 512, 0, s>>>(
                                ws_qb, swa_k[l], swa_v[l], tree_sk[l], tree_sv[l],
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                            mg_attn_merge_gate_sk_kernel<42, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                        } else if (M == 48) {
                            mg_attn_tc_split_tree_m16_kernel<false, 28><<<dim3(28, MG_KVH, mt16), 512, 0, s>>>(
                                ws_qb, swa_k[l], swa_v[l], tree_sk[l], tree_sv[l],
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                            mg_attn_merge_gate_sk_kernel<28, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                        } else {
                            mg_attn_tc_split_tree_m16_kernel<false, 21><<<dim3(21, MG_KVH, mt16), 512, 0, s>>>(
                                ws_qb, swa_k[l], swa_v[l], tree_sk[l], tree_sv[l],
                                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                            mg_attn_merge_gate_sk_kernel<21, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                        }
                    } else {
                        mg_attn_tc_split_tree_kernel<false, SPLITS><<<dim3(SPLITS, MG_KVH, m_tiles), 256, 0, s>>>(
                            ws_qb, swa_k[l], swa_v[l], tree_sk[l], tree_sv[l],
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            d_pos0, d_tree_depth, d_tree_mask, ws_attn_sp, M);
                        mg_attn_merge_gate_sk_kernel<SPLITS, 4><<<dim3(M, MG_QH), 32, 0, s>>>(ws_attn_sp, ws_sk, ws_ao, M);
                    }
                }
            }

            quant_act_512_kernel<<<M_pad, 512, 0, s>>>(ws_ao, ws_xq, ws_xs, ws_rs, 0.0f, M, MG_QDIM);
            float4 z4 = {0, 0, 0, 0};
#ifdef MG_PHOTON_KV
            launch_nvfp4_splitk4_auto(lw.o, z4, false, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#else
            launch_nvfp4_splitk4_noreduce(lw.o, z4, false, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
#endif

            post_norm_add_prenorm_quant_sk_reg_kernel<true, 4, 1024><<<M_pad, 1024, 0, s>>>(
                ws_sk, lw.post_attn_ln, lw.pre_ffn_ln, ws_res,
                ws_xq, ws_xs, ws_rs, lw.mlp_in_scale, M, MG_HIDDEN, MG_POST_EPS, MG_RMS_EPS,
                nullptr, 0.0f, 0.0f);

#ifdef MG_PHOTON_KV
            launch_nvfp4_swiglu_quant_auto(lw.mlp_gu, lw.mlp_gate_s2, lw.mlp_up_s2, lw.mlp_down.input_scale,
                                           ws_xq, ws_xs, ws_rs, ws_xq2, ws_xs2, ws_rs2, MG_INTER, M, tb, s);

            launch_nvfp4_splitk4_auto(lw.mlp_down, z4, false, ws_xq2, ws_xs2, ws_rs2, ws_sk, M, tb, s);
#else
            launch_nvfp4_swiglu_quant(lw.mlp_gu, lw.mlp_gate_s2, lw.mlp_up_s2, lw.mlp_down.input_scale,
                                      ws_xq, ws_xs, ws_rs, ws_xq2, ws_xs2, ws_rs2, MG_INTER, M, tb, s);

            launch_nvfp4_splitk4_noreduce(lw.mlp_down, z4, false, ws_xq2, ws_xs2, ws_rs2, ws_sk, M, tb, s);
#endif
        }

        post_norm_add_sk_kernel<4><<<M, 512, 0, s>>>(ws_sk, layers[MG_LAYERS - 1].post_ffn_ln, ws_res, M, MG_HIDDEN, MG_POST_EPS,
                                                      nullptr, 0.0f, 0.0f);
        for (int ti = 0; ti < DF_MG_TAPS; ++ti) {
            if (MG_LAYERS - 1 == df.tap_ids[ti] + tap_offset)
                mg_capture_tap_kernel<<<dim3((MG_HIDDEN + 255) / 256, M), 256, 0, s>>>(ws_res, ws_taps, M, MG_HIDDEN, ti);
        }
        rmsnorm_quant_512_kernel<false><<<M_pad, 512, 0, s>>>(ws_res, final_norm, ws_xq, ws_xs, ws_rs, M, MG_HIDDEN, MG_RMS_EPS);
        launch_nvfp4_mma(lm_head, ws_xq, ws_xs, ws_rs, ws_logits, M, tb, s);
        mg_argmax_rows_kernel<<<M, 256, 0, s>>>(ws_logits, d_out_ids, MG_VOCAB);
    }

    void run_forward_tree(const MgDraftTree& tr, int pos0, int* h_out_ids, bool inputs_on_dev = false) {
        int M = tr.M;
        int M_exec = (M <= 16) ? 16 : ((M <= 32) ? 32 : ((M <= 48) ? 48 : 64));
        CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
        int toks_pad[64] = {}, depth_pad[64] = {}; uint64_t mask_pad[64] = {};
        if (!inputs_on_dev) {
            for (int i = 0; i < M; ++i) { toks_pad[i] = tr.toks[i]; depth_pad[i] = tr.depth[i]; mask_pad[i] = tr.mask[i]; }
            for (int i = M; i < M_exec; ++i) { toks_pad[i] = 0; depth_pad[i] = 0; mask_pad[i] = 1ULL; }
            CUDA_CHECK(cudaMemcpyAsync(d_in_toks, toks_pad, (size_t)M_exec * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_tree_depth, depth_pad, (size_t)M_exec * 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_tree_mask, mask_pad, (size_t)M_exec * 8, cudaMemcpyHostToDevice, stream));
        }

        // Optimal crossover: M>=32 uses zero-split 1cta_TC_W4 below pos0=768, 1-wave M16 TC >=768
        bool short_ctx = (M_exec <= 16) ? (pos0 < 1024) : (pos0 < 768);
        if (use_graphs && (M_exec == 16 || M_exec == 32 || M_exec == 48 || M_exec == 64)) {
            auto& g  = short_ctx ? g_tree_s[M_exec]  : g_tree_l[M_exec];
            auto& ge = short_ctx ? ge_tree_s[M_exec] : ge_tree_l[M_exec];
            if (!ge) {
                if (short_ctx) emit_forward_tree_impl<8>(M_exec, stream);
                else emit_forward_tree_impl<32>(M_exec, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
                if (!inputs_on_dev) {
                    CUDA_CHECK(cudaMemcpyAsync(d_in_toks, toks_pad, (size_t)M_exec * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_tree_depth, depth_pad, (size_t)M_exec * 4, cudaMemcpyHostToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_tree_mask, mask_pad, (size_t)M_exec * 8, cudaMemcpyHostToDevice, stream));
                }
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                if (short_ctx) emit_forward_tree_impl<8>(M_exec, stream);
                else emit_forward_tree_impl<32>(M_exec, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g));
                CUDA_CHECK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(ge, stream));
        } else {
            if (short_ctx) emit_forward_tree_impl<8>(M_exec, stream);
            else emit_forward_tree_impl<32>(M_exec, stream);
        }
        if (h_out_ids)
            CUDA_CHECK(cudaMemcpyAsync(h_out_ids, d_out_ids, (size_t)M * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void commit_tree_path_and_ingest(const int* h_path, int path_len, int pos0) {
        CUDA_CHECK(cudaMemcpyAsync(d_path_nodes, h_path, (size_t)path_len * 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
#ifdef MG_PHOTON_KV
        mg_commit_tree_kv_photon_kernel<<<dim3(MG_LAYERS, path_len), 64, 0, stream>>>(d_ph_tbl, d_path_nodes, path_len, pos0);
        int max_blk_touch = (path_len + PH_BLK - 2) / PH_BLK + 2;
        mg_photon_update_blk_mean_all_kernel<<<dim3(13, max_blk_touch, MG_KVH), 32, 0, stream>>>(d_ph_tbl, d_pos0, path_len);
#else
        mg_commit_tree_kv_kernel<<<dim3(MG_LAYERS, path_len), 64, 0, stream>>>(d_tree_kv, d_path_nodes, path_len, pos0);
#endif
        int taps_dim = DF_MG_TAPS * MG_HIDDEN;
        mg_gather_taps_kernel<<<dim3(((taps_dim >> 2) + 255) / 256, path_len), 256, 0, stream>>>(
            ws_taps, ws_taps_acc, d_path_nodes, path_len, taps_dim);
        df.ingest_context_taps(ws_taps_acc, path_len, d_pos0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void run_draft_topk(int pos0, int anchor_tok, int* h_draft_out_16, float* h_topk_v, int* h_topk_id) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor_tok, 4, cudaMemcpyHostToDevice, stream));
        if (use_graphs) {
            if (!ge_draft) {
                mg_fill_mask_block_kernel<<<1, 32, 0, stream>>>(df.d_draft_toks, d_anchor, DF_MG_B, DF_MG_MASK_ID);
                df.draft_block16(emb_q, emb_s, emb_scale_2, lm_head, d_anchor, d_pos0, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                mg_fill_mask_block_kernel<<<1, 32, 0, stream>>>(df.d_draft_toks, d_anchor, DF_MG_B, DF_MG_MASK_ID);
                df.draft_block16(emb_q, emb_s, emb_scale_2, lm_head, d_anchor, d_pos0, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &g_draft));
                CUDA_CHECK(cudaGraphInstantiate(&ge_draft, g_draft, nullptr, nullptr, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(ge_draft, stream));
        } else {
            mg_fill_mask_block_kernel<<<1, 32, 0, stream>>>(df.d_draft_toks, d_anchor, DF_MG_B, DF_MG_MASK_ID);
            df.draft_block16(emb_q, emb_s, emb_scale_2, lm_head, d_anchor, d_pos0, stream);
        }
        if (h_draft_out_16)
            CUDA_CHECK(cudaMemcpyAsync(h_draft_out_16, df.d_draft_toks, DF_MG_B * 4, cudaMemcpyDeviceToHost, stream));
        if (h_topk_v)
            CUDA_CHECK(cudaMemcpyAsync(h_topk_v, df.ws_topk_v, DF_MG_SLOTS * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (h_topk_id)
            CUDA_CHECK(cudaMemcpyAsync(h_topk_id, df.ws_topk_id, DF_MG_SLOTS * 16 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void run_draft_sel_tree(int pos0, int anchor_tok, const int* lk_toks, int lk_len, const MgTreeBuildCfg& cfg, MgDraftTree& out_tr) {
        int budget = std::max(1, std::min(64, cfg.budget));
        int M_exec = (budget <= 16) ? 16 : ((budget <= 32) ? 32 : ((budget <= 48) ? 48 : 64));
        float inv_t = 1.0f / std::max(0.1f, cfg.prob_temp);
        CUDA_CHECK(cudaMemcpyAsync(d_pos0, &pos0, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor_tok, 4, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_lk_len, &lk_len, 4, cudaMemcpyHostToDevice, stream));
        if (lk_len > 0 && lk_toks)
            CUDA_CHECK(cudaMemcpyAsync(d_lk_toks, lk_toks, (size_t)std::min(lk_len, MAX_M) * 4, cudaMemcpyHostToDevice, stream));
        auto emit_sel = [&]() {
            mg_fill_mask_block_kernel<<<1, 32, 0, stream>>>(df.d_draft_toks, d_anchor, DF_MG_B, DF_MG_MASK_ID);
            df.draft_block16(emb_q, emb_s, emb_scale_2, lm_head, d_anchor, d_pos0, stream);
            df_mg_precompute_sel_scores_kernel<<<dim3(DF_MG_SLOTS, DF_MG_SEL_TOPK), 256, 0, stream>>>(
                df.ws_topk_v, df.ws_topk_id, df.ws_gproj, df.sel_pred_cb, df.sel_succ_cb,
                d_anchor, cfg.sel_alpha, inv_t, df.ws_sel_scores);
            df_mg_build_sel_tree_fast_kernel<<<1, 32, 0, stream>>>(
                df.ws_topk_id, df.ws_sel_scores, d_anchor, d_lk_toks, d_lk_len,
                budget, M_exec, cfg.beta_off, cfg.max_k_root, cfg.max_k_mid, cfg.keep_spine ? 1 : 0,
                d_in_toks, d_tree_depth, d_tree_mask, d_tree_out);
        };
        if (use_graphs) {
            if (!ge_draft_sel) {
                emit_sel();
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                emit_sel();
                CUDA_CHECK(cudaStreamEndCapture(stream, &g_draft_sel));
                CUDA_CHECK(cudaGraphInstantiate(&ge_draft_sel, g_draft_sel, nullptr, nullptr, 0));
            }
            CUDA_CHECK(cudaGraphLaunch(ge_draft_sel, stream));
        } else {
            emit_sel();
        }
        CUDA_CHECK(cudaMemcpyAsync(&out_tr, d_tree_out, sizeof(MgDraftTree), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    void run_draft(int pos0, int anchor_tok, int* h_draft_out_16) {
        run_draft_topk(pos0, anchor_tok, h_draft_out_16, nullptr, nullptr);
    }
};
