#pragma once
#include "tc_attn.cuh"

static constexpr int MG_TREE_MAX = 64;

// QK-Norm + RoPE (at pos0 + tree_depth[t]) -> write K/V to tiny L2-hot tree scratch [M, KVH*HD]
template <int SK>
__global__ void mg_qk_norm_rope_write_swa_tree_kernel(
    const float*   __restrict__ sk_partial,
    const int*     __restrict__ pos0_dev,
    const int*     __restrict__ tree_depth,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ tk_out,
    __nv_bfloat16* __restrict__ tv_out,
    int            M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + tree_depth[t];
    const size_t stride = (size_t)M * MG_QKVG_DIM;
    const float* row = sk_partial + (size_t)t * MG_QKVG_DIM;
    auto ld_sk = [&](size_t off) {
        float acc = row[off];
        #pragma unroll
        for (int s = 1; s < SK; ++s) acc += row[(size_t)s * stride + off];
        return acc;
    };
    if (h >= 34) {
        int vh = h - 34;
        size_t base = MG_QDIM + MG_KVDIM + vh * MG_HD;
        __nv_bfloat16* vd = tv_out + (size_t)t * MG_KVDIM + vh * MG_HD;
        vd[i] = __float2bfloat16(ld_sk(base + i));
        vd[i + 64] = __float2bfloat16(ld_sk(base + i + 64));
        return;
    }
    __shared__ float ws[2];
    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * MG_HD) : (size_t)(MG_QDIM + (h - 32) * MG_HD);
    float x0 = ld_sk(base + i), x1 = ld_sk(base + i + 64);
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)MG_HD) + MG_RMS_EPS);
    if (is_q) rstd *= MG_QK_SCALE;
    float n0 = x0 * rstd, n1 = x1 * rstd;
    float s, c; mg_rope_sincos(pos, i, 500000.0f, s, c);
    float r0 = n0 * c - n1 * s, r1 = n1 * c + n0 * s;
    if (is_q) {
        __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD;
        qd[i] = __float2bfloat16(r0); qd[i + 64] = __float2bfloat16(r1);
    } else {
        __nv_bfloat16* kd = tk_out + (size_t)t * MG_KVDIM + (h - 32) * MG_HD;
        kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1);
    }
}

template <int SK>
__global__ void mg_qk_norm_nope_write_global_fp8_tree_kernel(
    const float*        __restrict__ sk_partial,
    __nv_bfloat16*      __restrict__ q_out,
    __nv_fp8_storage_t* __restrict__ tk_out,
    __nv_fp8_storage_t* __restrict__ tv_out,
    float*              __restrict__ tks_out,
    float*              __restrict__ tvs_out,
    int                 M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const size_t stride = (size_t)M * MG_QKVG_DIM;
    const float* row = sk_partial + (size_t)t * MG_QKVG_DIM;
    auto ld_sk = [&](size_t off) {
        float acc = row[off];
        #pragma unroll
        for (int s = 1; s < SK; ++s) acc += row[(size_t)s * stride + off];
        return acc;
    };
    __shared__ float ws[2];
    if (h >= 34) {
        int vh = h - 34; size_t base = MG_QDIM + MG_KVDIM + vh * MG_HD;
        float v0 = ld_sk(base + i), v1 = ld_sk(base + i + 64);
        float am = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float gmax = fmaxf(ws[0], ws[1]);
        float sc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
        float isc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
        __nv_fp8_storage_t* vd = tv_out + ((size_t)t * MG_KVH + vh) * MG_HD;
        vd[i] = __nv_cvt_float_to_fp8(v0 * isc, __NV_SATFINITE, __NV_E4M3);
        vd[i + 64] = __nv_cvt_float_to_fp8(v1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) tvs_out[(size_t)t * MG_KVH + vh] = sc;
        return;
    }
    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * MG_HD) : (size_t)(MG_QDIM + (h - 32) * MG_HD);
    float x0 = ld_sk(base + i), x1 = ld_sk(base + i + 64);
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)MG_HD) + MG_RMS_EPS);
    if (is_q) {
        rstd *= MG_QK_SCALE;
        __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD;
        qd[i] = __float2bfloat16(x0 * rstd); qd[i + 64] = __float2bfloat16(x1 * rstd);
    } else {
        int kh = h - 32; float k0 = x0 * rstd, k1 = x1 * rstd;
        float am = warp_max_f32(fmaxf(fabsf(k0), fabsf(k1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float gmax = fmaxf(ws[0], ws[1]);
        float sc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
        float isc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
        __nv_fp8_storage_t* kd = tk_out + ((size_t)t * MG_KVH + kh) * MG_HD;
        kd[i] = __nv_cvt_float_to_fp8(k0 * isc, __NV_SATFINITE, __NV_E4M3);
        kd[i + 64] = __nv_cvt_float_to_fp8(k1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) tks_out[(size_t)t * MG_KVH + kh] = sc;
    }
}

// Short-context Tree Flash-Decoding + inline Gate SK8 (handles exact ancestor bitmask uint64_t!)
template <bool IS_GLOBAL_FP8, int SK, int Q_PER_CTA, int WARPS>
__launch_bounds__(WARPS * 32)
__global__ void mg_attn_1cta_gate_tree_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16*       __restrict__ k_bf16,
    const __nv_bfloat16*       __restrict__ v_bf16,
    const __nv_bfloat16*       __restrict__ tk_bf16,
    const __nv_bfloat16*       __restrict__ tv_bf16,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const __nv_fp8_storage_t*  __restrict__ tk_fp8,
    const __nv_fp8_storage_t*  __restrict__ tv_fp8,
    const float*               __restrict__ tk_sc,
    const float*               __restrict__ tv_sc,
    const float*               __restrict__ sk_partial,
    const int*                 __restrict__ pos0_dev,
    const int*                 __restrict__ tree_depth,
    const uint64_t*            __restrict__ tree_mask,
    float*                     __restrict__ out,
    int                        M)
{
    const int m = blockIdx.x, grp = blockIdx.y;
    const int qh0 = grp * Q_PER_CTA, kv_h = qh0 >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *pos0_dev;
    const int p_q = pos0 + tree_depth[m];
    const uint64_t mask_m = tree_mask[m];

    // Map each ancestor depth [0..depth_m] -> node index (100% BIT-EXACT warp partition vs non-tree mg_attn_1cta_gate_sk_kernel!)
    __shared__ int s_anc[64];
    if (threadIdx.x < M) {
        if ((mask_m >> threadIdx.x) & 1ULL) s_anc[tree_depth[threadIdx.x]] = threadIdx.x;
    }
    __syncthreads();

    const int my_lo = IS_GLOBAL_FP8 ? 0 : max(0, p_q - (MG_SWA_WIN - 1));
    const int total_k = p_q - my_lo + 1;
    const int per = (total_k + WARPS - 1) / WARPS;
    const int lo = my_lo + warp * per;
    const int hi = min(p_q + 1, lo + per);

    float qr[Q_PER_CTA][4];
    #pragma unroll
    for (int r = 0; r < Q_PER_CTA; ++r) {
        uint2 raw = *reinterpret_cast<const uint2*>(q + (size_t)m * MG_QDIM + (qh0 + r) * MG_HD + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        qr[r][0] = a.x * MG_ATTN_SCALE; qr[r][1] = a.y * MG_ATTN_SCALE;
        qr[r][2] = b.x * MG_ATTN_SCALE; qr[r][3] = b.y * MG_ATTN_SCALE;
    }
    float mr[Q_PER_CTA], lr[Q_PER_CTA], oa[Q_PER_CTA][4] = {};
    #pragma unroll
    for (int r = 0; r < Q_PER_CTA; ++r) { mr[r] = -1e30f; lr[r] = 0.0f; }

    auto step_kv = [&](float kf0, float kf1, float kf2, float kf3, float vf0, float vf1, float vf2, float vf3) {
        #pragma unroll
        for (int r = 0; r < Q_PER_CTA; ++r) {
            float d = warp_sum_f32(fmaf(qr[r][0], kf0, fmaf(qr[r][1], kf1, fmaf(qr[r][2], kf2, qr[r][3] * kf3))));
            float mn = fmaxf(mr[r], d);
            float al = (lr[r] == 0.0f) ? 0.0f : __expf(mr[r] - mn);
            float w = __expf(d - mn);
            lr[r] = fmaf(lr[r], al, w); mr[r] = mn;
            oa[r][0] = fmaf(oa[r][0], al, w * vf0); oa[r][1] = fmaf(oa[r][1], al, w * vf1);
            oa[r][2] = fmaf(oa[r][2], al, w * vf2); oa[r][3] = fmaf(oa[r][3], al, w * vf3);
        }
    };

    for (int p = lo; p < hi; ++p) {
        if constexpr (IS_GLOBAL_FP8) {
            const bool is_tr = (p >= pos0);
            const int idx = is_tr ? s_anc[p - pos0] : p;
            size_t base = ((size_t)idx * MG_KVH + kv_h) * MG_HD + lane * 4;
            float ks = __ldg((is_tr ? tk_sc : k_sc) + (size_t)idx * MG_KVH + kv_h);
            float vs = __ldg((is_tr ? tv_sc : v_sc) + (size_t)idx * MG_KVH + kv_h);
            uint32_t kb = *reinterpret_cast<const uint32_t*>((is_tr ? tk_fp8 : k_fp8) + base);
            uint32_t vb = *reinterpret_cast<const uint32_t*>((is_tr ? tv_fp8 : v_fp8) + base);
            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb & 0xFFFFu), __NV_E4M3);
            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb >> 16), __NV_E4M3);
            float2 k02 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
            float2 k12 = __half22float2(*reinterpret_cast<__half2*>(&kh1));
            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb & 0xFFFFu), __NV_E4M3);
            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb >> 16), __NV_E4M3);
            float2 v02 = __half22float2(*reinterpret_cast<__half2*>(&vh0));
            float2 v12 = __half22float2(*reinterpret_cast<__half2*>(&vh1));
            step_kv(k02.x*ks, k02.y*ks, k12.x*ks, k12.y*ks, v02.x*vs, v02.y*vs, v12.x*vs, v12.y*vs);
        } else {
            const bool is_tr = (p >= pos0);
            const int idx = is_tr ? s_anc[p - pos0] : (p & MG_SWA_MASK);
            uint2 kr = *reinterpret_cast<const uint2*>((is_tr ? tk_bf16 : k_bf16) + (size_t)idx * MG_KVDIM + kv_h * MG_HD + lane * 4);
            uint2 vr = *reinterpret_cast<const uint2*>((is_tr ? tv_bf16 : v_bf16) + (size_t)idx * MG_KVDIM + kv_h * MG_HD + lane * 4);
            float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
            float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
            float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
            float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
            step_kv(ka.x, ka.y, kb.x, kb.y, va.x, va.y, vb.x, vb.y);
        }
    }

    __shared__ float4 sm_o[Q_PER_CTA][WARPS][32];
    __shared__ float  sm_m[Q_PER_CTA][WARPS];
    __shared__ float  sm_l[Q_PER_CTA][WARPS];
    #pragma unroll
    for (int r = 0; r < Q_PER_CTA; ++r) {
        sm_o[r][warp][lane] = make_float4(oa[r][0], oa[r][1], oa[r][2], oa[r][3]);
        if (lane == 0) { sm_m[r][warp] = mr[r]; sm_l[r][warp] = lr[r]; }
    }
    __syncthreads();
    if (warp < Q_PER_CTA) {
        const int r = warp;
        float gm = -1e30f;
        #pragma unroll
        for (int s = 0; s < WARPS; ++s) if (sm_l[r][s] > 0.0f) gm = fmaxf(gm, sm_m[r][s]);
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0, gl = 0;
        #pragma unroll
        for (int s = 0; s < WARPS; ++s) {
            float ls = sm_l[r][s]; if (ls <= 0.0f) continue;
            float w = __expf(sm_m[r][s] - gm); gl += ls * w;
            float4 ov = sm_o[r][s][lane];
            o0 = fmaf(ov.x, w, o0); o1 = fmaf(ov.y, w, o1); o2 = fmaf(ov.z, w, o2); o3 = fmaf(ov.w, w, o3);
        }
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const size_t stride4 = ((size_t)M * MG_QKVG_DIM) >> 2;
        const size_t goff4 = ((size_t)m * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + (qh0 + r) * MG_HD) >> 2;
        const float4* gp4 = reinterpret_cast<const float4*>(sk_partial) + goff4 + lane;
        float4 gv = gp4[0];
        #pragma unroll
        for (int s = 1; s < SK; ++s) {
            float4 v = gp4[(size_t)s * stride4];
            gv.x += v.x; gv.y += v.y; gv.z += v.z; gv.w += v.w;
        }
        float4* dst4 = reinterpret_cast<float4*>(out + (size_t)m * MG_QDIM + (qh0 + r) * MG_HD + lane * 4);
        *dst4 = make_float4(
            (o0 * inv) * (1.0f / (1.0f + __expf(-gv.x))),
            (o1 * inv) * (1.0f / (1.0f + __expf(-gv.y))),
            (o2 * inv) * (1.0f / (1.0f + __expf(-gv.z))),
            (o3 * inv) * (1.0f / (1.0f + __expf(-gv.w))));
    }
}

// Long-context Tensor-Core m16n8k16 Tree Flash-Decoding!
// History [lo_all .. pos0 - 1] partitioned across SPLITS; split_id == SPLITS - 1 appends tree[0..M-1] with exact bitmask!
template <bool IS_GLOBAL_FP8, int SPLITS>
__launch_bounds__(256)
__global__ void mg_attn_tc_split_tree_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16*       __restrict__ k_bf16,
    const __nv_bfloat16*       __restrict__ v_bf16,
    const __nv_bfloat16*       __restrict__ tk_bf16,
    const __nv_bfloat16*       __restrict__ tv_bf16,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const __nv_fp8_storage_t*  __restrict__ tk_fp8,
    const __nv_fp8_storage_t*  __restrict__ tv_fp8,
    const float*               __restrict__ tk_sc,
    const float*               __restrict__ tv_sc,
    const int*                 __restrict__ pos0_dev,
    const int*                 __restrict__ tree_depth,
    const uint64_t*            __restrict__ tree_mask,
    float*                     __restrict__ split_ws,
    int                        M)
{
    const int split_id = blockIdx.x;
    const int kv_h     = blockIdx.y;
    const int m_tile   = blockIdx.z;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int q_idx    = m_tile * 8 + warp;
    const int qh_base  = kv_h * 16;

    const int pos0 = *pos0_dev;
    const int lo_all = IS_GLOBAL_FP8 ? 0 : max(0, pos0 - (MG_SWA_WIN - 1));
    const int total_h = max(0, pos0 - lo_all);
    const int per = ((total_h + SPLITS - 1) / SPLITS + 31) & ~31;
    const int k_begin = lo_all + split_id * per;
    const int k_end = min(pos0, k_begin + per);
    const bool do_tree = (split_id == SPLITS - 1);

    if (k_begin >= k_end && !do_tree) {
        if (q_idx < M && lane == 0) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint16_t s_k[32][MG_HD];
    __shared__ uint16_t s_vt[MG_HD][32];
    __shared__ float    s_ks[32];
    __shared__ float    s_vs[32];

    const __nv_bfloat16* qb = (q_idx < M) ? (q + (size_t)q_idx * MG_QDIM + qh_base * MG_HD) : nullptr;
    uint64_t mask_m = (q_idx < M) ? tree_mask[q_idx] : 0ULL;
    int my_lo = (q_idx < M) ? (IS_GLOBAL_FP8 ? 0 : max(0, (pos0 + tree_depth[q_idx]) - (MG_SWA_WIN - 1))) : 0;

    float oa[16][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    const int ld_t = tid >> 3;
    const int ld_c = (tid & 7) << 4;

    auto process_tile = [&](int cnt, uint32_t valid_bits, bool use_window, int p0_win) {
        if (q_idx < M) {
            float sc[4][4] = {};
            // Stream Q from L1/tex cache (eliminates qa[8][4] = 32 regs & kills ALL 188B local-mem spills!)
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int k0 = ki * 16 + t * 2;
                const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
                const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
                uint32_t qa_k[4];
                if constexpr (IS_GLOBAL_FP8) {
                    float2 f0 = __bfloat1622float2(__ldg(r0 + 0)), f1 = __bfloat1622float2(__ldg(r1 + 0));
                    float2 f2 = __bfloat1622float2(__ldg(r0 + 4)), f3 = __bfloat1622float2(__ldg(r1 + 4));
                    qa_k[0] = pack_f16x2(f0.x, f0.y); qa_k[1] = pack_f16x2(f1.x, f1.y);
                    qa_k[2] = pack_f16x2(f2.x, f2.y); qa_k[3] = pack_f16x2(f3.x, f3.y);
                } else {
                    __nv_bfloat162 b0 = __ldg(r0 + 0), b1 = __ldg(r1 + 0);
                    __nv_bfloat162 b2 = __ldg(r0 + 4), b3 = __ldg(r1 + 4);
                    qa_k[0] = *reinterpret_cast<uint32_t*>(&b0); qa_k[1] = *reinterpret_cast<uint32_t*>(&b1);
                    qa_k[2] = *reinterpret_cast<uint32_t*>(&b2); qa_k[3] = *reinterpret_cast<uint32_t*>(&b3);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int key = ni * 8 + g;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_k[key][k0]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 8]);
                    if constexpr (IS_GLOBAL_FP8) mma_f16_m16n8k16(sc[ni], qa_k, b);
                    else                         mma_bf16_m16n8k16(sc[ni], qa_k, b);
                }
            }
            int tk_beg = use_window ? max(0, my_lo - p0_win) : 0;
            float rmax0 = m0, rmax1 = m1;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                bool v0 = use_window ? (kc0 >= tk_beg && kc0 < cnt) : ((kc0 < cnt) && ((valid_bits >> kc0) & 1u));
                bool v1 = use_window ? (kc1 >= tk_beg && kc1 < cnt) : ((kc1 < cnt) && ((valid_bits >> kc1) & 1u));
                float ks0 = (IS_GLOBAL_FP8 ? s_ks[kc0] : 1.0f) * MG_ATTN_SCALE;
                float ks1 = (IS_GLOBAL_FP8 ? s_ks[kc1] : 1.0f) * MG_ATTN_SCALE;
                sc[ni][0] = v0 ? (sc[ni][0] * ks0) : -1e30f;
                sc[ni][1] = v1 ? (sc[ni][1] * ks1) : -1e30f;
                sc[ni][2] = v0 ? (sc[ni][2] * ks0) : -1e30f;
                sc[ni][3] = v1 ? (sc[ni][3] * ks1) : -1e30f;
                rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

            float al0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - rmax0);
            float al1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - rmax1);
            float sum0 = 0.0f, sum1 = 0.0f;
            uint32_t pa[2][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                bool v0 = use_window ? (kc0 >= tk_beg && kc0 < cnt) : ((kc0 < cnt) && ((valid_bits >> kc0) & 1u));
                bool v1 = use_window ? (kc1 >= tk_beg && kc1 < cnt) : ((kc1 < cnt) && ((valid_bits >> kc1) & 1u));
                float w00 = v0 ? __expf(sc[ni][0] - rmax0) : 0.0f;
                float w01 = v1 ? __expf(sc[ni][1] - rmax0) : 0.0f;
                float w10 = v0 ? __expf(sc[ni][2] - rmax1) : 0.0f;
                float w11 = v1 ? __expf(sc[ni][3] - rmax1) : 0.0f;
                sum0 += w00 + w01;
                sum1 += w10 + w11;
                if constexpr (IS_GLOBAL_FP8) {
                    float vs0 = v0 ? s_vs[kc0] : 0.0f;
                    float vs1 = v1 ? s_vs[kc1] : 0.0f;
                    w00 *= vs0; w01 *= vs1; w10 *= vs0; w11 *= vs1;
                }
                int kt = ni >> 1, hi_k = (ni & 1) << 1;
                if constexpr (IS_GLOBAL_FP8) {
                    pa[kt][hi_k + 0] = pack_f16x2(w00, w01);
                    pa[kt][hi_k + 1] = pack_f16x2(w10, w11);
                } else {
                    pa[kt][hi_k + 0] = pack_bf16x2(w00, w01);
                    pa[kt][hi_k + 1] = pack_bf16x2(w10, w11);
                }
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 = fmaf(l0, al0, sum0); m0 = rmax0;
            l1 = fmaf(l1, al1, sum1); m1 = rmax1;

            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                oa[ni][0] *= al0; oa[ni][1] *= al0;
                oa[ni][2] *= al1; oa[ni][3] *= al1;
                int dim = ni * 8 + g;
                uint32_t b0[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2 + 8])
                };
                uint32_t b1[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2 + 8])
                };
                if constexpr (IS_GLOBAL_FP8) {
                    mma_f16_m16n8k16(oa[ni], pa[0], b0);
                    mma_f16_m16n8k16(oa[ni], pa[1], b1);
                } else {
                    mma_bf16_m16n8k16(oa[ni], pa[0], b0);
                    mma_bf16_m16n8k16(oa[ni], pa[1], b1);
                }
            }
        }
    };

    // 1) History tiles [k_begin .. k_end)
    for (int p0 = k_begin; p0 < k_end; p0 += 32) {
        int cnt = min(32, k_end - p0);
        if (ld_t < cnt) {
            int p = p0 + ld_t;
            if constexpr (IS_GLOBAL_FP8) {
                if (ld_c == 0) {
                    s_ks[ld_t] = __ldg(k_sc + (size_t)p * MG_KVH + kv_h);
                    s_vs[ld_t] = __ldg(v_sc + (size_t)p * MG_KVH + kv_h);
                }
                size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + ld_c;
                uint4 kb = *reinterpret_cast<const uint4*>(k_fp8 + base);
                uint4 vb = *reinterpret_cast<const uint4*>(v_fp8 + base);
                uint32_t kw[4] = {kb.x, kb.y, kb.z, kb.w}, vw[4] = {vb.x, vb.y, vb.z, vb.w};
                uint32_t* sk32 = reinterpret_cast<uint32_t*>(&s_k[ld_t][ld_c]);
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] & 0xFFFFu), __NV_E4M3);
                    __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] >> 16), __NV_E4M3);
                    sk32[w * 2 + 0] = *reinterpret_cast<uint32_t*>(&kh0);
                    sk32[w * 2 + 1] = *reinterpret_cast<uint32_t*>(&kh1);
                    __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] & 0xFFFFu), __NV_E4M3);
                    __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] >> 16), __NV_E4M3);
                    const uint16_t* vh0_p = reinterpret_cast<const uint16_t*>(&vh0);
                    const uint16_t* vh1_p = reinterpret_cast<const uint16_t*>(&vh1);
                    s_vt[ld_c + w * 4 + 0][ld_t] = vh0_p[0]; s_vt[ld_c + w * 4 + 1][ld_t] = vh0_p[1];
                    s_vt[ld_c + w * 4 + 2][ld_t] = vh1_p[0]; s_vt[ld_c + w * 4 + 3][ld_t] = vh1_p[1];
                }
            } else {
                int slot = p & MG_SWA_MASK;
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + ld_c);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + ld_c);
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = *reinterpret_cast<const uint4*>(kp);
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
                uint4 v0 = *reinterpret_cast<const uint4*>(vp), v1 = *reinterpret_cast<const uint4*>(vp + 8);
                const uint16_t* w0 = reinterpret_cast<const uint16_t*>(&v0), *w1 = reinterpret_cast<const uint16_t*>(&v1);
                #pragma unroll
                for (int c = 0; c < 8; ++c) { s_vt[ld_c + c][ld_t] = w0[c]; s_vt[ld_c + 8 + c][ld_t] = w1[c]; }
            }
        } else {
            if constexpr (IS_GLOBAL_FP8) { if (ld_c == 0) { s_ks[ld_t] = 0.0f; s_vs[ld_t] = 0.0f; } }
            *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = make_uint4(0,0,0,0);
            #pragma unroll
            for (int c = 0; c < 16; ++c) s_vt[ld_c + c][ld_t] = 0;
        }
        __syncthreads();
        process_tile(cnt, 0u, true, p0);
        __syncthreads();
    }

    // 2) Tree scratch tiles [0 .. M) — executed once on split_id == SPLITS - 1
    if (do_tree) {
        for (int j0 = 0; j0 < M; j0 += 32) {
            int cnt = min(32, M - j0);
            if (ld_t < cnt) {
                int j = j0 + ld_t;
                if constexpr (IS_GLOBAL_FP8) {
                    if (ld_c == 0) {
                        s_ks[ld_t] = __ldg(tk_sc + (size_t)j * MG_KVH + kv_h);
                        s_vs[ld_t] = __ldg(tv_sc + (size_t)j * MG_KVH + kv_h);
                    }
                    size_t base = ((size_t)j * MG_KVH + kv_h) * MG_HD + ld_c;
                    uint4 kb = *reinterpret_cast<const uint4*>(tk_fp8 + base);
                    uint4 vb = *reinterpret_cast<const uint4*>(tv_fp8 + base);
                    uint32_t kw[4] = {kb.x, kb.y, kb.z, kb.w}, vw[4] = {vb.x, vb.y, vb.z, vb.w};
                    uint32_t* sk32 = reinterpret_cast<uint32_t*>(&s_k[ld_t][ld_c]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] >> 16), __NV_E4M3);
                        sk32[w * 2 + 0] = *reinterpret_cast<uint32_t*>(&kh0);
                        sk32[w * 2 + 1] = *reinterpret_cast<uint32_t*>(&kh1);
                        __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] >> 16), __NV_E4M3);
                        const uint16_t* vh0_p = reinterpret_cast<const uint16_t*>(&vh0);
                        const uint16_t* vh1_p = reinterpret_cast<const uint16_t*>(&vh1);
                        s_vt[ld_c + w * 4 + 0][ld_t] = vh0_p[0]; s_vt[ld_c + w * 4 + 1][ld_t] = vh0_p[1];
                        s_vt[ld_c + w * 4 + 2][ld_t] = vh1_p[0]; s_vt[ld_c + w * 4 + 3][ld_t] = vh1_p[1];
                    }
                } else {
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(tk_bf16 + (size_t)j * MG_KVDIM + kv_h * MG_HD + ld_c);
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(tv_bf16 + (size_t)j * MG_KVDIM + kv_h * MG_HD + ld_c);
                    *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = *reinterpret_cast<const uint4*>(kp);
                    *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
                    uint4 v0 = *reinterpret_cast<const uint4*>(vp), v1 = *reinterpret_cast<const uint4*>(vp + 8);
                    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(&v0), *w1 = reinterpret_cast<const uint16_t*>(&v1);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) { s_vt[ld_c + c][ld_t] = w0[c]; s_vt[ld_c + 8 + c][ld_t] = w1[c]; }
                }
            } else {
                if constexpr (IS_GLOBAL_FP8) { if (ld_c == 0) { s_ks[ld_t] = 0.0f; s_vs[ld_t] = 0.0f; } }
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 16; ++c) s_vt[ld_c + c][ld_t] = 0;
            }
            __syncthreads();
            uint32_t vbits = (uint32_t)(mask_m >> j0);
            if (vbits != 0u) process_tile(cnt, vbits, false, 0);
            __syncthreads();
        }
    }

    if (q_idx < M) {
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0 = ni * 8 + t * 2;
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[d0] = oa[ni][0]; op0[d0 + 1] = oa[ni][1];
            op1[d0] = oa[ni][2]; op1[d0 + 1] = oa[ni][3];
        }
        if (t == 0) {
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[MG_HD] = m0; op0[MG_HD + 1] = l0;
            op1[MG_HD] = m1; op1[MG_HD + 1] = l1;
        }
    }
}

// High-reuse 512-thread (16 Q-tokens/CTA = 256x KV reuse!) Long-ctx Tensor-Core Tree Flash-Decoding!
// Halves KV DRAM traffic & L2 pressure for M=32, 48, 64 across ALL contexts (320 .. 128K+)!
template <bool IS_GLOBAL_FP8, int SPLITS>
__launch_bounds__(512)
__global__ void mg_attn_tc_split_tree_m16_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16*       __restrict__ k_bf16,
    const __nv_bfloat16*       __restrict__ v_bf16,
    const __nv_bfloat16*       __restrict__ tk_bf16,
    const __nv_bfloat16*       __restrict__ tv_bf16,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const __nv_fp8_storage_t*  __restrict__ tk_fp8,
    const __nv_fp8_storage_t*  __restrict__ tv_fp8,
    const float*               __restrict__ tk_sc,
    const float*               __restrict__ tv_sc,
    const int*                 __restrict__ pos0_dev,
    const int*                 __restrict__ tree_depth,
    const uint64_t*            __restrict__ tree_mask,
    float*                     __restrict__ split_ws,
    int                        M)
{
    const int split_id = blockIdx.x;
    const int kv_h     = blockIdx.y;
    const int m_tile   = blockIdx.z; // 16 Q-tokens per CTA!
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;   // 0..15
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int q_idx    = m_tile * 16 + warp;
    const int qh_base  = kv_h * 16;

    const int pos0 = *pos0_dev;
    const int lo_all = IS_GLOBAL_FP8 ? 0 : max(0, pos0 - (MG_SWA_WIN - 1));
    const int total_h = max(0, pos0 - lo_all);
    const int per = ((total_h + SPLITS - 1) / SPLITS + 31) & ~31;
    const int k_begin = lo_all + split_id * per;
    const int k_end = min(pos0, k_begin + per);
    const bool do_tree = (split_id == SPLITS - 1);

    if (k_begin >= k_end && !do_tree) {
        if (q_idx < M && lane == 0) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
            }
        }
        return;
    }

    __shared__ uint16_t s_k[32][MG_HD];
    __shared__ uint16_t s_vt[MG_HD][32];
    __shared__ float    s_ks[32];
    __shared__ float    s_vs[32];

    const __nv_bfloat16* qb = (q_idx < M) ? (q + (size_t)q_idx * MG_QDIM + qh_base * MG_HD) : nullptr;
    uint64_t mask_m = (q_idx < M) ? tree_mask[q_idx] : 0ULL;
    int my_lo = (q_idx < M) ? (IS_GLOBAL_FP8 ? 0 : max(0, (pos0 + tree_depth[q_idx]) - (MG_SWA_WIN - 1))) : 0;

    float oa[16][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    const int ld_t = tid >> 3;
    const int ld_c = (tid & 7) << 4;

    auto process_tile = [&](int cnt, uint32_t valid_bits, bool use_window, int p0_win) {
        if (q_idx < M) {
            float sc[4][4] = {};
            // Stream Q from L1/tex cache (eliminates qa[8][4] = 32 regs & kills ALL 188B local-mem spills!)
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int k0 = ki * 16 + t * 2;
                const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
                const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
                uint32_t qa_k[4];
                if constexpr (IS_GLOBAL_FP8) {
                    float2 f0 = __bfloat1622float2(__ldg(r0 + 0)), f1 = __bfloat1622float2(__ldg(r1 + 0));
                    float2 f2 = __bfloat1622float2(__ldg(r0 + 4)), f3 = __bfloat1622float2(__ldg(r1 + 4));
                    qa_k[0] = pack_f16x2(f0.x, f0.y); qa_k[1] = pack_f16x2(f1.x, f1.y);
                    qa_k[2] = pack_f16x2(f2.x, f2.y); qa_k[3] = pack_f16x2(f3.x, f3.y);
                } else {
                    __nv_bfloat162 b0 = __ldg(r0 + 0), b1 = __ldg(r1 + 0);
                    __nv_bfloat162 b2 = __ldg(r0 + 4), b3 = __ldg(r1 + 4);
                    qa_k[0] = *reinterpret_cast<uint32_t*>(&b0); qa_k[1] = *reinterpret_cast<uint32_t*>(&b1);
                    qa_k[2] = *reinterpret_cast<uint32_t*>(&b2); qa_k[3] = *reinterpret_cast<uint32_t*>(&b3);
                }
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int key = ni * 8 + g;
                    uint32_t b[2];
                    b[0] = *reinterpret_cast<const uint32_t*>(&s_k[key][k0]);
                    b[1] = *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 8]);
                    if constexpr (IS_GLOBAL_FP8) mma_f16_m16n8k16(sc[ni], qa_k, b);
                    else                         mma_bf16_m16n8k16(sc[ni], qa_k, b);
                }
            }
            int tk_beg = use_window ? max(0, my_lo - p0_win) : 0;
            float rmax0 = m0, rmax1 = m1;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                bool v0 = use_window ? (kc0 >= tk_beg && kc0 < cnt) : ((kc0 < cnt) && ((valid_bits >> kc0) & 1u));
                bool v1 = use_window ? (kc1 >= tk_beg && kc1 < cnt) : ((kc1 < cnt) && ((valid_bits >> kc1) & 1u));
                float ks0 = (IS_GLOBAL_FP8 ? s_ks[kc0] : 1.0f) * MG_ATTN_SCALE;
                float ks1 = (IS_GLOBAL_FP8 ? s_ks[kc1] : 1.0f) * MG_ATTN_SCALE;
                sc[ni][0] = v0 ? (sc[ni][0] * ks0) : -1e30f;
                sc[ni][1] = v1 ? (sc[ni][1] * ks1) : -1e30f;
                sc[ni][2] = v0 ? (sc[ni][2] * ks0) : -1e30f;
                sc[ni][3] = v1 ? (sc[ni][3] * ks1) : -1e30f;
                rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

            float al0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - rmax0);
            float al1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - rmax1);
            float sum0 = 0.0f, sum1 = 0.0f;
            uint32_t pa[2][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                bool v0 = use_window ? (kc0 >= tk_beg && kc0 < cnt) : ((kc0 < cnt) && ((valid_bits >> kc0) & 1u));
                bool v1 = use_window ? (kc1 >= tk_beg && kc1 < cnt) : ((kc1 < cnt) && ((valid_bits >> kc1) & 1u));
                float w00 = v0 ? __expf(sc[ni][0] - rmax0) : 0.0f;
                float w01 = v1 ? __expf(sc[ni][1] - rmax0) : 0.0f;
                float w10 = v0 ? __expf(sc[ni][2] - rmax1) : 0.0f;
                float w11 = v1 ? __expf(sc[ni][3] - rmax1) : 0.0f;
                sum0 += w00 + w01;
                sum1 += w10 + w11;
                if constexpr (IS_GLOBAL_FP8) {
                    float vs0 = v0 ? s_vs[kc0] : 0.0f;
                    float vs1 = v1 ? s_vs[kc1] : 0.0f;
                    w00 *= vs0; w01 *= vs1; w10 *= vs0; w11 *= vs1;
                }
                int kt = ni >> 1, hi_k = (ni & 1) << 1;
                if constexpr (IS_GLOBAL_FP8) {
                    pa[kt][hi_k + 0] = pack_f16x2(w00, w01);
                    pa[kt][hi_k + 1] = pack_f16x2(w10, w11);
                } else {
                    pa[kt][hi_k + 0] = pack_bf16x2(w00, w01);
                    pa[kt][hi_k + 1] = pack_bf16x2(w10, w11);
                }
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 = fmaf(l0, al0, sum0); m0 = rmax0;
            l1 = fmaf(l1, al1, sum1); m1 = rmax1;

            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                oa[ni][0] *= al0; oa[ni][1] *= al0;
                oa[ni][2] *= al1; oa[ni][3] *= al1;
                int dim = ni * 8 + g;
                uint32_t b0[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2 + 8])
                };
                uint32_t b1[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2]),
                    *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2 + 8])
                };
                if constexpr (IS_GLOBAL_FP8) {
                    mma_f16_m16n8k16(oa[ni], pa[0], b0);
                    mma_f16_m16n8k16(oa[ni], pa[1], b1);
                } else {
                    mma_bf16_m16n8k16(oa[ni], pa[0], b0);
                    mma_bf16_m16n8k16(oa[ni], pa[1], b1);
                }
            }
        }
    };

    for (int p0 = k_begin; p0 < k_end; p0 += 32) {
        int cnt = min(32, k_end - p0);
        if (tid < 256) {
            if (ld_t < cnt) {
                int p = p0 + ld_t;
                if constexpr (IS_GLOBAL_FP8) {
                    if (ld_c == 0) {
                        s_ks[ld_t] = __ldg(k_sc + (size_t)p * MG_KVH + kv_h);
                        s_vs[ld_t] = __ldg(v_sc + (size_t)p * MG_KVH + kv_h);
                    }
                    size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + ld_c;
                    uint4 kb = *reinterpret_cast<const uint4*>(k_fp8 + base);
                    uint4 vb = *reinterpret_cast<const uint4*>(v_fp8 + base);
                    uint32_t kw[4] = {kb.x, kb.y, kb.z, kb.w}, vw[4] = {vb.x, vb.y, vb.z, vb.w};
                    uint32_t* sk32 = reinterpret_cast<uint32_t*>(&s_k[ld_t][ld_c]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] >> 16), __NV_E4M3);
                        sk32[w * 2 + 0] = *reinterpret_cast<uint32_t*>(&kh0);
                        sk32[w * 2 + 1] = *reinterpret_cast<uint32_t*>(&kh1);
                        __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] >> 16), __NV_E4M3);
                        const uint16_t* vh0_p = reinterpret_cast<const uint16_t*>(&vh0);
                        const uint16_t* vh1_p = reinterpret_cast<const uint16_t*>(&vh1);
                        s_vt[ld_c + w * 4 + 0][ld_t] = vh0_p[0]; s_vt[ld_c + w * 4 + 1][ld_t] = vh0_p[1];
                        s_vt[ld_c + w * 4 + 2][ld_t] = vh1_p[0]; s_vt[ld_c + w * 4 + 3][ld_t] = vh1_p[1];
                    }
                } else {
                    int slot = p & MG_SWA_MASK;
                    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + ld_c);
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + ld_c);
                    *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = *reinterpret_cast<const uint4*>(kp);
                    *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
                    uint4 v0 = *reinterpret_cast<const uint4*>(vp), v1 = *reinterpret_cast<const uint4*>(vp + 8);
                    const uint16_t* w0 = reinterpret_cast<const uint16_t*>(&v0), *w1 = reinterpret_cast<const uint16_t*>(&v1);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) { s_vt[ld_c + c][ld_t] = w0[c]; s_vt[ld_c + 8 + c][ld_t] = w1[c]; }
                }
            } else {
                if constexpr (IS_GLOBAL_FP8) { if (ld_c == 0) { s_ks[ld_t] = 0.0f; s_vs[ld_t] = 0.0f; } }
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = make_uint4(0,0,0,0);
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 16; ++c) s_vt[ld_c + c][ld_t] = 0;
            }
        }
        __syncthreads();
        process_tile(cnt, 0u, true, p0);
        __syncthreads();
    }

    if (do_tree) {
        for (int j0 = 0; j0 < M; j0 += 32) {
            int cnt = min(32, M - j0);
            if (tid < 256) {
                if (ld_t < cnt) {
                    int j = j0 + ld_t;
                    if constexpr (IS_GLOBAL_FP8) {
                        if (ld_c == 0) {
                            s_ks[ld_t] = __ldg(tk_sc + (size_t)j * MG_KVH + kv_h);
                            s_vs[ld_t] = __ldg(tv_sc + (size_t)j * MG_KVH + kv_h);
                        }
                        size_t base = ((size_t)j * MG_KVH + kv_h) * MG_HD + ld_c;
                        uint4 kb = *reinterpret_cast<const uint4*>(tk_fp8 + base);
                        uint4 vb = *reinterpret_cast<const uint4*>(tv_fp8 + base);
                        uint32_t kw[4] = {kb.x, kb.y, kb.z, kb.w}, vw[4] = {vb.x, vb.y, vb.z, vb.w};
                        uint32_t* sk32 = reinterpret_cast<uint32_t*>(&s_k[ld_t][ld_c]);
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] & 0xFFFFu), __NV_E4M3);
                            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] >> 16), __NV_E4M3);
                            sk32[w * 2 + 0] = *reinterpret_cast<uint32_t*>(&kh0);
                            sk32[w * 2 + 1] = *reinterpret_cast<uint32_t*>(&kh1);
                            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] & 0xFFFFu), __NV_E4M3);
                            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] >> 16), __NV_E4M3);
                            const uint16_t* vh0_p = reinterpret_cast<const uint16_t*>(&vh0);
                            const uint16_t* vh1_p = reinterpret_cast<const uint16_t*>(&vh1);
                            s_vt[ld_c + w * 4 + 0][ld_t] = vh0_p[0]; s_vt[ld_c + w * 4 + 1][ld_t] = vh0_p[1];
                            s_vt[ld_c + w * 4 + 2][ld_t] = vh1_p[0]; s_vt[ld_c + w * 4 + 3][ld_t] = vh1_p[1];
                        }
                    } else {
                        const uint16_t* kp = reinterpret_cast<const uint16_t*>(tk_bf16 + (size_t)j * MG_KVDIM + kv_h * MG_HD + ld_c);
                        const uint16_t* vp = reinterpret_cast<const uint16_t*>(tv_bf16 + (size_t)j * MG_KVDIM + kv_h * MG_HD + ld_c);
                        *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = *reinterpret_cast<const uint4*>(kp);
                        *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
                        uint4 v0 = *reinterpret_cast<const uint4*>(vp), v1 = *reinterpret_cast<const uint4*>(vp + 8);
                        const uint16_t* w0 = reinterpret_cast<const uint16_t*>(&v0), *w1 = reinterpret_cast<const uint16_t*>(&v1);
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) { s_vt[ld_c + c][ld_t] = w0[c]; s_vt[ld_c + 8 + c][ld_t] = w1[c]; }
                    }
                } else {
                    if constexpr (IS_GLOBAL_FP8) { if (ld_c == 0) { s_ks[ld_t] = 0.0f; s_vs[ld_t] = 0.0f; } }
                    *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = make_uint4(0,0,0,0);
                    *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = make_uint4(0,0,0,0);
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) s_vt[ld_c + c][ld_t] = 0;
                }
            }
            __syncthreads();
            uint32_t vbits = (uint32_t)(mask_m >> j0);
            if (vbits != 0u) process_tile(cnt, vbits, false, 0);
            __syncthreads();
        }
    }

    if (q_idx < M) {
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0 = ni * 8 + t * 2;
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[d0] = oa[ni][0]; op0[d0 + 1] = oa[ni][1];
            op1[d0] = oa[ni][2]; op1[d0 + 1] = oa[ni][3];
        }
        if (t == 0) {
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[MG_HD] = m0; op0[MG_HD + 1] = l0;
            op1[MG_HD] = m1; op1[MG_HD + 1] = l1;
        }
    }
}

// Zero-split, zero-ws_attn_sp, zero-merge_gate Tensor-Core Tree Attention for M>=32 at pos0 < 768!
// Grid: dim3(M, MG_KVH) = 64/96/128 CTAs; 4 warps split history in 32KB static smem & fuse sigmoid(gate).
template <bool IS_GLOBAL_FP8, int WARPS>
__launch_bounds__(WARPS * 32)
__global__ void mg_attn_tc_1cta_gate_tree_kernel(
    const __nv_bfloat16*      __restrict__ q,
    const __nv_bfloat16*      __restrict__ k_bf16,
    const __nv_bfloat16*      __restrict__ v_bf16,
    const __nv_bfloat16*      __restrict__ tk_bf16,
    const __nv_bfloat16*      __restrict__ tv_bf16,
    const __nv_fp8_storage_t* __restrict__ k_fp8,
    const __nv_fp8_storage_t* __restrict__ v_fp8,
    const float*              __restrict__ k_sc,
    const float*              __restrict__ v_sc,
    const __nv_fp8_storage_t* __restrict__ tk_fp8,
    const __nv_fp8_storage_t* __restrict__ tv_fp8,
    const float*              __restrict__ tk_sc,
    const float*              __restrict__ tv_sc,
    const float*              __restrict__ sk_partial,
    const int*                __restrict__ pos0_dev,
    const int*                __restrict__ tree_depth,
    const uint64_t*           __restrict__ tree_mask,
    float*                    __restrict__ out,
    int M)
{
    const int q_idx = blockIdx.x, kv_h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int qh_base = kv_h * 16;

    const int pos0 = *pos0_dev;
    const int my_lo = IS_GLOBAL_FP8 ? 0 : max(0, (pos0 + tree_depth[q_idx]) - (MG_SWA_WIN - 1));
    const uint64_t mask_m = tree_mask[q_idx];
    const __nv_bfloat16* qb = q + (size_t)q_idx * MG_QDIM + qh_base * MG_HD;

    __shared__ uint16_t s_k[WARPS][16][MG_HD];
    __shared__ uint16_t s_vt[WARPS][MG_HD][16];
    __shared__ float    s_ks[WARPS][16];
    __shared__ float    s_vs[WARPS][16];

    float oa[16][4] = {};
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    auto process_16 = [&](int cnt, uint16_t vbits) {
        float sc[2][4] = {};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
            uint32_t qa[4];
            if constexpr (IS_GLOBAL_FP8) {
                float2 f0 = __bfloat1622float2(__ldg(r0 + 0)), f1 = __bfloat1622float2(__ldg(r1 + 0));
                float2 f2 = __bfloat1622float2(__ldg(r0 + 4)), f3 = __bfloat1622float2(__ldg(r1 + 4));
                qa[0] = pack_f16x2(f0.x, f0.y); qa[1] = pack_f16x2(f1.x, f1.y);
                qa[2] = pack_f16x2(f2.x, f2.y); qa[3] = pack_f16x2(f3.x, f3.y);
            } else {
                __nv_bfloat162 b0 = __ldg(r0 + 0), b1 = __ldg(r1 + 0), b2 = __ldg(r0 + 4), b3 = __ldg(r1 + 4);
                qa[0] = *reinterpret_cast<uint32_t*>(&b0); qa[1] = *reinterpret_cast<uint32_t*>(&b1);
                qa[2] = *reinterpret_cast<uint32_t*>(&b2); qa[3] = *reinterpret_cast<uint32_t*>(&b3);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int key = ni * 8 + g;
                uint32_t b[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_k[warp][key][k0]),
                    *reinterpret_cast<const uint32_t*>(&s_k[warp][key][k0 + 8])
                };
                if constexpr (IS_GLOBAL_FP8) mma_f16_m16n8k16(sc[ni], qa, b);
                else                         mma_bf16_m16n8k16(sc[ni], qa, b);
            }
        }
        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
            bool ok0 = (kc0 < cnt) && ((vbits >> kc0) & 1u);
            bool ok1 = (kc1 < cnt) && ((vbits >> kc1) & 1u);
            float ks0 = (IS_GLOBAL_FP8 ? s_ks[warp][kc0] : 1.0f) * MG_ATTN_SCALE;
            float ks1 = (IS_GLOBAL_FP8 ? s_ks[warp][kc1] : 1.0f) * MG_ATTN_SCALE;
            sc[ni][0] = ok0 ? (sc[ni][0] * ks0) : -1e30f;
            sc[ni][1] = ok1 ? (sc[ni][1] * ks1) : -1e30f;
            sc[ni][2] = ok0 ? (sc[ni][2] * ks0) : -1e30f;
            sc[ni][3] = ok1 ? (sc[ni][3] * ks1) : -1e30f;
            rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1]));
            rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
        float al0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - rmax0);
        float al1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - rmax1);
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t pa[4];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
            bool ok0 = (kc0 < cnt) && ((vbits >> kc0) & 1u);
            bool ok1 = (kc1 < cnt) && ((vbits >> kc1) & 1u);
            float w00 = ok0 ? __expf(sc[ni][0] - rmax0) : 0.0f;
            float w01 = ok1 ? __expf(sc[ni][1] - rmax0) : 0.0f;
            float w10 = ok0 ? __expf(sc[ni][2] - rmax1) : 0.0f;
            float w11 = ok1 ? __expf(sc[ni][3] - rmax1) : 0.0f;
            sum0 += w00 + w01; sum1 += w10 + w11;
            if constexpr (IS_GLOBAL_FP8) {
                float vs0 = ok0 ? s_vs[warp][kc0] : 0.0f;
                float vs1 = ok1 ? s_vs[warp][kc1] : 0.0f;
                w00 *= vs0; w01 *= vs1; w10 *= vs0; w11 *= vs1;
            }
            int hk = ni << 1;
            if constexpr (IS_GLOBAL_FP8) { pa[hk] = pack_f16x2(w00, w01); pa[hk + 1] = pack_f16x2(w10, w11); }
            else                         { pa[hk] = pack_bf16x2(w00, w01); pa[hk + 1] = pack_bf16x2(w10, w11); }
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = fmaf(l0, al0, sum0); m0 = rmax0;
        l1 = fmaf(l1, al1, sum1); m1 = rmax1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            oa[ni][0] *= al0; oa[ni][1] *= al0; oa[ni][2] *= al1; oa[ni][3] *= al1;
            int dim = ni * 8 + g;
            uint32_t b0[2] = {
                *reinterpret_cast<const uint32_t*>(&s_vt[warp][dim][t * 2]),
                *reinterpret_cast<const uint32_t*>(&s_vt[warp][dim][t * 2 + 8])
            };
            if constexpr (IS_GLOBAL_FP8) mma_f16_m16n8k16(oa[ni], pa, b0);
            else                         mma_bf16_m16n8k16(oa[ni], pa, b0);
        }
    };

    auto load_hist16 = [&](int p0, int cnt) {
        int lk = lane >> 1, lc0 = (lane & 1) << 6;
        if (lk < cnt) {
            int p = p0 + lk;
            if constexpr (IS_GLOBAL_FP8) {
                if (lc0 == 0) { s_ks[warp][lk] = __ldg(k_sc + (size_t)p * MG_KVH + kv_h); s_vs[warp][lk] = __ldg(v_sc + (size_t)p * MG_KVH + kv_h); }
                size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + lc0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int c = lc0 + j * 16;
                    uint4 kb = *reinterpret_cast<const uint4*>(k_fp8 + base + j * 16);
                    uint4 vb = *reinterpret_cast<const uint4*>(v_fp8 + base + j * 16);
                    uint32_t kw[4] = {kb.x,kb.y,kb.z,kb.w}, vw[4] = {vb.x,vb.y,vb.z,vb.w};
                    uint32_t* sk32 = reinterpret_cast<uint32_t*>(&s_k[warp][lk][c]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] >> 16), __NV_E4M3);
                        sk32[w*2] = *reinterpret_cast<uint32_t*>(&kh0); sk32[w*2+1] = *reinterpret_cast<uint32_t*>(&kh1);
                        __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] >> 16), __NV_E4M3);
                        const uint16_t* vp0 = reinterpret_cast<const uint16_t*>(&vh0), *vp1 = reinterpret_cast<const uint16_t*>(&vh1);
                        s_vt[warp][c + w*4 + 0][lk] = vp0[0]; s_vt[warp][c + w*4 + 1][lk] = vp0[1];
                        s_vt[warp][c + w*4 + 2][lk] = vp1[0]; s_vt[warp][c + w*4 + 3][lk] = vp1[1];
                    }
                }
            } else {
                int slot = p & MG_SWA_MASK;
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lc0);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lc0);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    *reinterpret_cast<uint4*>(&s_k[warp][lk][lc0 + j*8]) = *reinterpret_cast<const uint4*>(kp + j*8);
                    uint4 vq = *reinterpret_cast<const uint4*>(vp + j*8);
                    const uint16_t* wq = reinterpret_cast<const uint16_t*>(&vq);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) s_vt[warp][lc0 + j*8 + c][lk] = wq[c];
                }
            }
        } else {
            if constexpr (IS_GLOBAL_FP8) { if (lc0 == 0) { s_ks[warp][lk] = 0.0f; s_vs[warp][lk] = 0.0f; } }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                *reinterpret_cast<uint4*>(&s_k[warp][lk][lc0 + j*8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[warp][lc0 + j*8 + c][lk] = 0;
            }
        }
        __syncwarp();
    };

    auto load_tree16 = [&](int j0, int cnt) {
        int lk = lane >> 1, lc0 = (lane & 1) << 6;
        if (lk < cnt) {
            int j = j0 + lk;
            if constexpr (IS_GLOBAL_FP8) {
                if (lc0 == 0) { s_ks[warp][lk] = __ldg(tk_sc + (size_t)j * MG_KVH + kv_h); s_vs[warp][lk] = __ldg(tv_sc + (size_t)j * MG_KVH + kv_h); }
                size_t base = ((size_t)j * MG_KVH + kv_h) * MG_HD + lc0;
                #pragma unroll
                for (int qj = 0; qj < 4; ++qj) {
                    int c = lc0 + qj * 16;
                    uint4 kb = *reinterpret_cast<const uint4*>(tk_fp8 + base + qj * 16);
                    uint4 vb = *reinterpret_cast<const uint4*>(tv_fp8 + base + qj * 16);
                    uint32_t kw[4] = {kb.x,kb.y,kb.z,kb.w}, vw[4] = {vb.x,vb.y,vb.z,vb.w};
                    uint32_t* sk32 = reinterpret_cast<uint32_t*>(&s_k[warp][lk][c]);
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kw[w] >> 16), __NV_E4M3);
                        sk32[w*2] = *reinterpret_cast<uint32_t*>(&kh0); sk32[w*2+1] = *reinterpret_cast<uint32_t*>(&kh1);
                        __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] & 0xFFFFu), __NV_E4M3);
                        __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vw[w] >> 16), __NV_E4M3);
                        const uint16_t* vp0 = reinterpret_cast<const uint16_t*>(&vh0), *vp1 = reinterpret_cast<const uint16_t*>(&vh1);
                        s_vt[warp][c + w*4 + 0][lk] = vp0[0]; s_vt[warp][c + w*4 + 1][lk] = vp0[1];
                        s_vt[warp][c + w*4 + 2][lk] = vp1[0]; s_vt[warp][c + w*4 + 3][lk] = vp1[1];
                    }
                }
            } else {
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(tk_bf16 + (size_t)j * MG_KVDIM + kv_h * MG_HD + lc0);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(tv_bf16 + (size_t)j * MG_KVDIM + kv_h * MG_HD + lc0);
                #pragma unroll
                for (int qj = 0; qj < 8; ++qj) {
                    *reinterpret_cast<uint4*>(&s_k[warp][lk][lc0 + qj*8]) = *reinterpret_cast<const uint4*>(kp + qj*8);
                    uint4 vq = *reinterpret_cast<const uint4*>(vp + qj*8);
                    const uint16_t* wq = reinterpret_cast<const uint16_t*>(&vq);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) s_vt[warp][lc0 + qj*8 + c][lk] = wq[c];
                }
            }
        } else {
            if constexpr (IS_GLOBAL_FP8) { if (lc0 == 0) { s_ks[warp][lk] = 0.0f; s_vs[warp][lk] = 0.0f; } }
            #pragma unroll
            for (int qj = 0; qj < 8; ++qj) {
                *reinterpret_cast<uint4*>(&s_k[warp][lk][lc0 + qj*8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[warp][lc0 + qj*8 + c][lk] = 0;
            }
        }
        __syncwarp();
    };

    for (int p0 = my_lo + warp * 16; p0 < pos0; p0 += WARPS * 16) {
        int cnt = min(16, pos0 - p0);
        load_hist16(p0, cnt);
        process_16(cnt, 0xFFFFu);
    }
    for (int j0 = warp * 16; j0 < M; j0 += WARPS * 16) {
        uint16_t vb = (uint16_t)(mask_m >> j0);
        if (vb != 0u) {
            int cnt = min(16, M - j0);
            load_tree16(j0, cnt);
            process_16(cnt, vb);
        }
    }

    __syncthreads();
    float* s_o = reinterpret_cast<float*>(&s_k[0][0][0]);
    __shared__ float s_m[WARPS][16];
    __shared__ float s_l[WARPS][16];
    if (t == 0) {
        s_m[warp][g] = m0; s_l[warp][g] = l0;
        s_m[warp][g + 8] = m1; s_l[warp][g + 8] = l1;
    }
    const size_t g_stride4 = ((size_t)M * MG_QKVG_DIM) >> 2;
    const size_t g_base4 = ((size_t)q_idx * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + qh_base * MG_HD) >> 2;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0 = ni * 8 + t * 2;
            s_o[(warp * 8 + g) * MG_HD + d0 + 0] = oa[ni][half * 2 + 0];
            s_o[(warp * 8 + g) * MG_HD + d0 + 1] = oa[ni][half * 2 + 1];
        }
        __syncthreads();
        for (int hl = warp; hl < 8; hl += WARPS) {
            const int ln = lane;
            int qhl = half * 8 + hl;
            float gm = -1e30f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) if (s_l[w][qhl] > 0.0f) gm = fmaxf(gm, s_m[w][qhl]);
            float gl = 0.0f, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                float lw = s_l[w][qhl];
                if (lw <= 0.0f) continue;
                float al = __expf(s_m[w][qhl] - gm);
                gl += lw * al;
                float4 ov = *reinterpret_cast<const float4*>(&s_o[(w * 8 + hl) * MG_HD + ln * 4]);
                o0 = fmaf(ov.x, al, o0); o1 = fmaf(ov.y, al, o1); o2 = fmaf(ov.z, al, o2); o3 = fmaf(ov.w, al, o3);
            }
            float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            const float4* gp4 = reinterpret_cast<const float4*>(sk_partial) + g_base4 + qhl * 32 + ln;
            float4 gv = gp4[0];
            gv.x += gp4[g_stride4].x + gp4[2 * g_stride4].x + gp4[3 * g_stride4].x;
            gv.y += gp4[g_stride4].y + gp4[2 * g_stride4].y + gp4[3 * g_stride4].y;
            gv.z += gp4[g_stride4].z + gp4[2 * g_stride4].z + gp4[3 * g_stride4].z;
            gv.w += gp4[g_stride4].w + gp4[2 * g_stride4].w + gp4[3 * g_stride4].w;
            float4* dst4 = reinterpret_cast<float4*>(out + (size_t)q_idx * MG_QDIM + (qh_base + qhl) * MG_HD + ln * 4);
            *dst4 = make_float4(
                (o0 * inv) * (1.0f / (1.0f + __expf(-gv.x))),
                (o1 * inv) * (1.0f / (1.0f + __expf(-gv.y))),
                (o2 * inv) * (1.0f / (1.0f + __expf(-gv.z))),
                (o3 * inv) * (1.0f / (1.0f + __expf(-gv.w))));
        }
        __syncthreads();
    }
}

// Single-launch commit of ONLY the winning tree path into SWA rings & Global FP8 KV!
// Launch: grid(MG_LAYERS, path_len), block(64) (4 elements per thread -> 256 KV dims!)
struct MgTreeKvTable {
    __nv_bfloat16* swa_k[MG_LAYERS];
    __nv_bfloat16* swa_v[MG_LAYERS];
    __nv_bfloat16* tree_sk[MG_LAYERS];
    __nv_bfloat16* tree_sv[MG_LAYERS];
    __nv_fp8_storage_t* glb_k[MG_LAYERS];
    __nv_fp8_storage_t* glb_v[MG_LAYERS];
    float* glb_ks[MG_LAYERS];
    float* glb_vs[MG_LAYERS];
    __nv_fp8_storage_t* tree_gk[MG_LAYERS];
    __nv_fp8_storage_t* tree_gv[MG_LAYERS];
    float* tree_gks[MG_LAYERS];
    float* tree_gvs[MG_LAYERS];
};

__global__ void mg_commit_tree_kv_kernel(
    const MgTreeKvTable* __restrict__ tbl,
    const int* __restrict__ path_nodes,
    int path_len,
    int pos0)
{
    const int l = blockIdx.x, d = blockIdx.y, tid = threadIdx.x;
    if (d >= path_len) return;
    const int node = path_nodes[d];
    const int dst_pos = pos0 + d;
    if ((l & 3) == 3) {
        size_t s_off = (size_t)node * MG_KVDIM + tid * 4;
        size_t d_off = (size_t)dst_pos * MG_KVDIM + tid * 4;
        *reinterpret_cast<uint32_t*>(tbl->glb_k[l] + d_off) = *reinterpret_cast<const uint32_t*>(tbl->tree_gk[l] + s_off);
        *reinterpret_cast<uint32_t*>(tbl->glb_v[l] + d_off) = *reinterpret_cast<const uint32_t*>(tbl->tree_gv[l] + s_off);
        if (tid < MG_KVH) {
            tbl->glb_ks[l][(size_t)dst_pos * MG_KVH + tid] = tbl->tree_gks[l][(size_t)node * MG_KVH + tid];
            tbl->glb_vs[l][(size_t)dst_pos * MG_KVH + tid] = tbl->tree_gvs[l][(size_t)node * MG_KVH + tid];
        }
    } else {
        int slot = dst_pos & MG_SWA_MASK;
        size_t s_off = (size_t)node * MG_KVDIM + tid * 4;
        size_t d_off = (size_t)slot * MG_KVDIM + tid * 4;
        *reinterpret_cast<uint2*>(tbl->swa_k[l] + d_off) = *reinterpret_cast<const uint2*>(tbl->tree_sk[l] + s_off);
        *reinterpret_cast<uint2*>(tbl->swa_v[l] + d_off) = *reinterpret_cast<const uint2*>(tbl->tree_sv[l] + s_off);
    }
}

__global__ void mg_gather_taps_kernel(
    const float* __restrict__ src_taps,
    float*       __restrict__ dst_taps,
    const int*   __restrict__ path_nodes,
    int          path_len,
    int          taps_dim)
{
    const int row = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const int d4 = taps_dim >> 2;
    if (row >= path_len || i >= d4) return;
    int node = path_nodes[row];
    reinterpret_cast<float4*>(dst_taps + (size_t)row * taps_dim)[i] =
        reinterpret_cast<const float4*>(src_taps + (size_t)node * taps_dim)[i];
}
