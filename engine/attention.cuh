#pragma once
#include "nvfp4_kernels.cuh"

static constexpr int MG_HIDDEN     = 6656;
static constexpr int MG_INTER      = 19968;
static constexpr int MG_LAYERS     = 52;
static constexpr int MG_QH         = 32;
static constexpr int MG_KVH        = 2;
static constexpr int MG_HD         = 128;
static constexpr int MG_QDIM       = MG_QH * MG_HD;           // 4096
static constexpr int MG_KVDIM      = MG_KVH * MG_HD;          // 256
static constexpr int MG_QKVG_DIM   = MG_QDIM + 2 * MG_KVDIM + MG_QDIM; // 8704
static constexpr int MG_VOCAB      = 202048;
static constexpr int MG_SWA_WIN    = 2048;
static constexpr int MG_SWA_RING   = 8192;            // power of 2, > window + largest prefill chunk + rollback room
static constexpr int MG_SWA_MASK   = MG_SWA_RING - 1;
static constexpr int MG_ATTN_SPLITS_MAX = 48;
static constexpr int MG_ATTN_STRIDE = MG_HD + 4;              // 132
static constexpr float MG_RMS_EPS   = 1e-5f;
static constexpr float MG_POST_EPS  = 1e-8f;
static constexpr float MG_QK_SCALE  = 3.87f;
static constexpr float MG_OUT_MULT  = 0.19611613513818404f;
static constexpr float MG_SOFTCAP   = 20.0f;
static constexpr float MG_ATTN_SCALE = 0.08838834764831844f;

// Precomputed double-precision RoPE inverse frequencies (theta=500000, head_dim=128) — eliminates pow()!
__device__ __constant__ double c_mg_rope_inv_freq[64] = {
    1.00000000000000000e+00, 8.14494391993748057e-01, 6.63401114589328027e-01, 5.40336493545334824e-01,
    4.40101045565694545e-01, 3.58459835613847066e-01, 2.91963526279681533e-01, 2.37802658632744110e-01,
    1.93688930482524376e-01, 1.57758547849386058e-01, 1.28493450050608120e-01, 1.04657196842140111e-01,
    8.52427002298947751e-02, 6.94297015524089923e-02, 5.65499869274623328e-02, 4.60596469103299878e-02,
    3.75153240412977196e-02, 3.05560179434978829e-02, 2.48872060245858505e-02, 2.02704891408469926e-02,
    1.65101996365378005e-02, 1.34479649272786914e-02, 1.09532924885090830e-02, 8.92139508823309924e-03,
    7.26642622703165031e-03, 5.91846346477092231e-03, 4.82055530428749830e-03, 3.92631526276879184e-03,
    3.19796177130328416e-03, 2.60472191667093385e-03, 2.12153137771019675e-03, 1.72797542514879156e-03,
    1.40742629699394538e-03, 1.14634082124200668e-03, 9.33688164345137860e-04, 7.60483770509270804e-04,
    6.19409767346962003e-04, 5.04505781611730961e-04, 4.10917134267879154e-04, 3.34689695467222749e-04,
    2.72602875948278962e-04, 2.22033513950171547e-04, 1.80845050449322101e-04, 1.47297278244245057e-04,
    1.19972806008074540e-04, 9.77171770673977233e-05, 7.95900926164628981e-05, 6.48256847751003578e-05,
    5.28001586171759710e-05, 4.30054328446376524e-05, 3.50276842133015772e-05, 2.85298524124720944e-05,
    2.32374048828416080e-05, 1.89267369889184487e-05, 1.54157211214266799e-05, 1.25560187570548224e-05,
    1.02268067847144927e-05, 8.32967679291995308e-06, 6.78447502132920612e-06, 5.52591683815235403e-06,
    4.50082825824112266e-06, 3.66589941621339972e-06, 2.98585453349015004e-06, 2.43196177526119553e-06,
};

__device__ __forceinline__ void mg_rope_sincos(int pos, int pair, float theta, float& s, float& c) {
    (void)theta;
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    double angle = (double)pos * c_mg_rope_inv_freq[pair];
    double turns = angle * kInvTwoPi;
    float reduced = (float)(angle - nearbyint(turns) * kTwoPi);
    sincosf(reduced, &s, &c);
}

// Parameterized Split-K + Q_PER_CTA/WARPS Flash-Decoding kernels!
template <int SK>
__global__ void mg_qk_norm_rope_write_swa_sk_kernel(
    const float*   __restrict__ sk_partial,
    const int*     __restrict__ pos0_dev,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int            M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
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
        __nv_bfloat16* vd = v_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + vh * MG_HD;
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
    if (is_q) { __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD; qd[i] = __float2bfloat16(r0); qd[i + 64] = __float2bfloat16(r1); }
    else { __nv_bfloat16* kd = k_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + (h - 32) * MG_HD; kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1); }
}

template <int SK>
__global__ void mg_qk_norm_nope_write_global_fp8_sk_kernel(
    const float*        __restrict__ sk_partial,
    const int*          __restrict__ pos0_dev,
    __nv_bfloat16*      __restrict__ q_out,
    __nv_fp8_storage_t* __restrict__ k_cache,
    __nv_fp8_storage_t* __restrict__ v_cache,
    float*              __restrict__ k_scale,
    float*              __restrict__ v_scale,
    int                 M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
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
        __nv_fp8_storage_t* vd = v_cache + ((size_t)pos * MG_KVH + vh) * MG_HD;
        vd[i] = __nv_cvt_float_to_fp8(v0 * isc, __NV_SATFINITE, __NV_E4M3);
        vd[i + 64] = __nv_cvt_float_to_fp8(v1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) v_scale[(size_t)pos * MG_KVH + vh] = sc;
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
        __nv_fp8_storage_t* kd = k_cache + ((size_t)pos * MG_KVH + kh) * MG_HD;
        kd[i] = __nv_cvt_float_to_fp8(k0 * isc, __NV_SATFINITE, __NV_E4M3);
        kd[i + 64] = __nv_cvt_float_to_fp8(k1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) k_scale[(size_t)pos * MG_KVH + kh] = sc;
    }
}

// Single-wave 128-CTA (M=16, Q_PER_CTA=4, WARPS=16) Flash-Decoding + inline Gate SK reduce!
template <bool IS_GLOBAL_FP8, int SK, int Q_PER_CTA, int WARPS>
__launch_bounds__(WARPS * 32)
__global__ void mg_attn_1cta_gate_sk_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16*       __restrict__ k_bf16,
    const __nv_bfloat16*       __restrict__ v_bf16,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const float*               __restrict__ sk_partial,
    const int*                 __restrict__ pos0_dev,
    float*                     __restrict__ out,
    int                        M)
{
    const int m = blockIdx.x, grp = blockIdx.y;
    const int qh0 = grp * Q_PER_CTA, kv_h = qh0 >> 4;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos0 = *pos0_dev, p_q = pos0 + m;
    const int my_lo = IS_GLOBAL_FP8 ? 0 : max(0, p_q - (MG_SWA_WIN - 1));
    const int total_k = p_q - my_lo + 1;
    const int per = (total_k + WARPS - 1) / WARPS;
    const int lo = my_lo + warp * per, hi = min(p_q + 1, lo + per);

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

    for (int p = lo; p < hi; ++p) {
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        if constexpr (IS_GLOBAL_FP8) {
            size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + lane * 4;
            float ks = __ldg(k_sc + (size_t)p * MG_KVH + kv_h);
            float vs = __ldg(v_sc + (size_t)p * MG_KVH + kv_h);
            uint32_t kb = *reinterpret_cast<const uint32_t*>(k_fp8 + base);
            uint32_t vb = *reinterpret_cast<const uint32_t*>(v_fp8 + base);
            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb & 0xFFFFu), __NV_E4M3);
            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb >> 16), __NV_E4M3);
            float2 k02 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
            float2 k12 = __half22float2(*reinterpret_cast<__half2*>(&kh1));
            kf0 = k02.x * ks; kf1 = k02.y * ks; kf2 = k12.x * ks; kf3 = k12.y * ks;
            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb & 0xFFFFu), __NV_E4M3);
            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb >> 16), __NV_E4M3);
            float2 v02 = __half22float2(*reinterpret_cast<__half2*>(&vh0));
            float2 v12 = __half22float2(*reinterpret_cast<__half2*>(&vh1));
            vf0 = v02.x * vs; vf1 = v02.y * vs; vf2 = v12.x * vs; vf3 = v12.y * vs;
        } else {
            int slot = p & MG_SWA_MASK;
            uint2 kr = *reinterpret_cast<const uint2*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lane * 4);
            uint2 vr = *reinterpret_cast<const uint2*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lane * 4);
            float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
            float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
            float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
            float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
            kf0 = ka.x; kf1 = ka.y; kf2 = kb.x; kf3 = kb.y;
            vf0 = va.x; vf1 = va.y; vf2 = vb.x; vf3 = vb.y;
        }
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

template <int SPLITS, int SK>
__global__ void mg_attn_merge_gate_sk_kernel(
    const float* __restrict__ split_ws,
    const float* __restrict__ sk_partial,
    float*       __restrict__ out,
    int          M)
{
    const int m = blockIdx.x, qh = blockIdx.y, lane = threadIdx.x;
    const float* base = split_ws + ((size_t)(m * MG_QH + qh) * SPLITS) * MG_ATTN_STRIDE;
    float gm = -1e30f;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * MG_ATTN_STRIDE + MG_HD]);
    }
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, gl = 0;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls <= 0.0f) continue;
        float w = __expf(base[s * MG_ATTN_STRIDE + MG_HD] - gm); gl += ls * w;
        float4 ov = *reinterpret_cast<const float4*>(base + s * MG_ATTN_STRIDE + lane * 4);
        o0 = fmaf(ov.x, w, o0); o1 = fmaf(ov.y, w, o1); o2 = fmaf(ov.z, w, o2); o3 = fmaf(ov.w, w, o3);
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t stride4 = ((size_t)M * MG_QKVG_DIM) >> 2;
    const size_t goff4 = ((size_t)m * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + qh * MG_HD) >> 2;
    const float4* gp4 = reinterpret_cast<const float4*>(sk_partial) + goff4 + lane;
    float4 gv = gp4[0];
    #pragma unroll
    for (int s = 1; s < SK; ++s) {
        float4 v = gp4[(size_t)s * stride4];
        gv.x += v.x; gv.y += v.y; gv.z += v.z; gv.w += v.w;
    }
    float4* dst4 = reinterpret_cast<float4*>(out + (size_t)m * MG_QDIM + qh * MG_HD + lane * 4);
    *dst4 = make_float4(
        (o0 * inv) * (1.0f / (1.0f + __expf(-gv.x))),
        (o1 * inv) * (1.0f / (1.0f + __expf(-gv.y))),
        (o2 * inv) * (1.0f / (1.0f + __expf(-gv.z))),
        (o3 * inv) * (1.0f / (1.0f + __expf(-gv.w))));
}

// Fused Split-K4 reduce + QK-Norm + RoPE + SWA ring write (ZERO ws_qkvg DRAM write+read!)
__global__ void mg_qk_norm_rope_write_swa_sk4_kernel(
    const float*   __restrict__ sk_partial,
    const int*     __restrict__ pos0_dev,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int            M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const size_t stride = (size_t)M * MG_QKVG_DIM;
    const float* row = sk_partial + (size_t)t * MG_QKVG_DIM;
    auto ld_sk4 = [&](size_t off) {
        return row[off] + row[stride + off] + row[2 * stride + off] + row[3 * stride + off];
    };

    if (h >= 34) {
        int vh = h - 34;
        size_t base = MG_QDIM + MG_KVDIM + vh * MG_HD;
        __nv_bfloat16* vd = v_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + vh * MG_HD;
        vd[i] = __float2bfloat16(ld_sk4(base + i));
        vd[i + 64] = __float2bfloat16(ld_sk4(base + i + 64));
        return;
    }

    __shared__ float ws[2];
    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * MG_HD) : (size_t)(MG_QDIM + (h - 32) * MG_HD);
    float x0 = ld_sk4(base + i), x1 = ld_sk4(base + i + 64);
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)MG_HD) + MG_RMS_EPS);
    if (is_q) rstd *= MG_QK_SCALE;
    float n0 = x0 * rstd, n1 = x1 * rstd;
    float s, c;
    mg_rope_sincos(pos, i, 500000.0f, s, c);
    float r0 = n0 * c - n1 * s;
    float r1 = n1 * c + n0 * s;
    if (is_q) {
        __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD;
        qd[i] = __float2bfloat16(r0); qd[i + 64] = __float2bfloat16(r1);
    } else {
        __nv_bfloat16* kd = k_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + (h - 32) * MG_HD;
        kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1);
    }
}

__global__ void mg_qk_norm_nope_write_global_fp8_sk4_kernel(
    const float*        __restrict__ sk_partial,
    const int*          __restrict__ pos0_dev,
    __nv_bfloat16*      __restrict__ q_out,
    __nv_fp8_storage_t* __restrict__ k_cache,
    __nv_fp8_storage_t* __restrict__ v_cache,
    float*              __restrict__ k_scale,
    float*              __restrict__ v_scale,
    int                 M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const size_t stride = (size_t)M * MG_QKVG_DIM;
    const float* row = sk_partial + (size_t)t * MG_QKVG_DIM;
    auto ld_sk4 = [&](size_t off) {
        return row[off] + row[stride + off] + row[2 * stride + off] + row[3 * stride + off];
    };
    __shared__ float ws[2];

    if (h >= 34) {
        int vh = h - 34;
        size_t base = MG_QDIM + MG_KVDIM + vh * MG_HD;
        float v0 = ld_sk4(base + i), v1 = ld_sk4(base + i + 64);
        float am = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float gmax = fmaxf(ws[0], ws[1]);
        float sc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
        float isc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
        __nv_fp8_storage_t* vd = v_cache + ((size_t)pos * MG_KVH + vh) * MG_HD;
        vd[i] = __nv_cvt_float_to_fp8(v0 * isc, __NV_SATFINITE, __NV_E4M3);
        vd[i + 64] = __nv_cvt_float_to_fp8(v1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) v_scale[(size_t)pos * MG_KVH + vh] = sc;
        return;
    }

    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * MG_HD) : (size_t)(MG_QDIM + (h - 32) * MG_HD);
    float x0 = ld_sk4(base + i), x1 = ld_sk4(base + i + 64);
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)MG_HD) + MG_RMS_EPS);
    if (is_q) {
        rstd *= MG_QK_SCALE;
        __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD;
        qd[i] = __float2bfloat16(x0 * rstd); qd[i + 64] = __float2bfloat16(x1 * rstd);
    } else {
        int kh = h - 32;
        float k0 = x0 * rstd, k1 = x1 * rstd;
        float am = warp_max_f32(fmaxf(fabsf(k0), fabsf(k1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float gmax = fmaxf(ws[0], ws[1]);
        float sc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
        float isc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
        __nv_fp8_storage_t* kd = k_cache + ((size_t)pos * MG_KVH + kh) * MG_HD;
        kd[i] = __nv_cvt_float_to_fp8(k0 * isc, __NV_SATFINITE, __NV_E4M3);
        kd[i + 64] = __nv_cvt_float_to_fp8(k1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) k_scale[(size_t)pos * MG_KVH + kh] = sc;
    }
}

// Single-CTA Flash-Decoding + Inline Gate SK4 (ZERO ws_attn_sp DRAM traffic, ZERO merge launch!)
// Launch: grid(M, MG_QH / 2), block(256) -> 8 warps split KV inside 1 CTA, 2 Q-heads reuse each K/V load!
// For M=16: 256 CTAs saturates ALL 170 SMs! Used for ALL SWA layers (always <=2048 keys!) & short GLOBAL layers!
template <bool IS_GLOBAL_FP8>
__launch_bounds__(256)
__global__ void mg_attn_1cta_gate_sk4_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16*       __restrict__ k_bf16,
    const __nv_bfloat16*       __restrict__ v_bf16,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const float*               __restrict__ sk_partial,
    const int*                 __restrict__ pos0_dev,
    float*                     __restrict__ out,
    int                        M)
{
    const int m = blockIdx.x;
    const int grp = blockIdx.y; // 0..15 -> 2 Q heads sharing 1 KV head
    const int qh0 = grp * 2;
    const int kv_h = qh0 >> 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int pos0 = *pos0_dev;
    const int p_q = pos0 + m;
    const int my_lo = IS_GLOBAL_FP8 ? 0 : max(0, p_q - (MG_SWA_WIN - 1));
    const int total_k = p_q - my_lo + 1;
    const int per = (total_k + 7) >> 3;
    const int lo = my_lo + warp * per;
    const int hi = min(p_q + 1, lo + per);

    float qr[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        uint2 raw = *reinterpret_cast<const uint2*>(q + (size_t)m * MG_QDIM + (qh0 + r) * MG_HD + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        qr[r][0] = a.x * MG_ATTN_SCALE; qr[r][1] = a.y * MG_ATTN_SCALE;
        qr[r][2] = b.x * MG_ATTN_SCALE; qr[r][3] = b.y * MG_ATTN_SCALE;
    }

    float mr[2] = {-1e30f, -1e30f};
    float lr[2] = {0.0f, 0.0f};
    float oa[2][4] = {};

    for (int p = lo; p < hi; ++p) {
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        if constexpr (IS_GLOBAL_FP8) {
            size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + lane * 4;
            float ks = __ldg(k_sc + (size_t)p * MG_KVH + kv_h);
            float vs = __ldg(v_sc + (size_t)p * MG_KVH + kv_h);
            uint32_t kb = *reinterpret_cast<const uint32_t*>(k_fp8 + base);
            uint32_t vb = *reinterpret_cast<const uint32_t*>(v_fp8 + base);
            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb & 0xFFFFu), __NV_E4M3);
            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb >> 16), __NV_E4M3);
            float2 k02 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
            float2 k12 = __half22float2(*reinterpret_cast<__half2*>(&kh1));
            kf0 = k02.x * ks; kf1 = k02.y * ks; kf2 = k12.x * ks; kf3 = k12.y * ks;
            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb & 0xFFFFu), __NV_E4M3);
            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb >> 16), __NV_E4M3);
            float2 v02 = __half22float2(*reinterpret_cast<__half2*>(&vh0));
            float2 v12 = __half22float2(*reinterpret_cast<__half2*>(&vh1));
            vf0 = v02.x * vs; vf1 = v02.y * vs; vf2 = v12.x * vs; vf3 = v12.y * vs;
        } else {
            int slot = p & MG_SWA_MASK;
            uint2 kr = *reinterpret_cast<const uint2*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lane * 4);
            uint2 vr = *reinterpret_cast<const uint2*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lane * 4);
            float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
            float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
            float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
            float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
            kf0 = ka.x; kf1 = ka.y; kf2 = kb.x; kf3 = kb.y;
            vf0 = va.x; vf1 = va.y; vf2 = vb.x; vf3 = vb.y;
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float d = warp_sum_f32(fmaf(qr[r][0], kf0, fmaf(qr[r][1], kf1, fmaf(qr[r][2], kf2, qr[r][3] * kf3))));
            float mn = fmaxf(mr[r], d);
            float al = (lr[r] == 0.0f) ? 0.0f : __expf(mr[r] - mn);
            float w = __expf(d - mn);
            lr[r] = fmaf(lr[r], al, w); mr[r] = mn;
            oa[r][0] = fmaf(oa[r][0], al, w * vf0); oa[r][1] = fmaf(oa[r][1], al, w * vf1);
            oa[r][2] = fmaf(oa[r][2], al, w * vf2); oa[r][3] = fmaf(oa[r][3], al, w * vf3);
        }
    }

    __shared__ float4 sm_o[2][8][32];
    __shared__ float  sm_m[2][8];
    __shared__ float  sm_l[2][8];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        sm_o[r][warp][lane] = make_float4(oa[r][0], oa[r][1], oa[r][2], oa[r][3]);
        if (lane == 0) { sm_m[r][warp] = mr[r]; sm_l[r][warp] = lr[r]; }
    }
    __syncthreads();

    if (warp < 2) {
        const int r = warp;
        float gm = -1e30f;
        #pragma unroll
        for (int s = 0; s < 8; ++s) if (sm_l[r][s] > 0.0f) gm = fmaxf(gm, sm_m[r][s]);
        float o0 = 0, o1 = 0, o2 = 0, o3 = 0, gl = 0;
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            float ls = sm_l[r][s];
            if (ls <= 0.0f) continue;
            float w = __expf(sm_m[r][s] - gm);
            gl += ls * w;
            float4 ov = sm_o[r][s][lane];
            o0 = fmaf(ov.x, w, o0); o1 = fmaf(ov.y, w, o1);
            o2 = fmaf(ov.z, w, o2); o3 = fmaf(ov.w, w, o3);
        }
        float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const size_t stride4 = ((size_t)M * MG_QKVG_DIM) >> 2;
        const size_t goff4 = ((size_t)m * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + (qh0 + r) * MG_HD) >> 2;
        const float4* gp4 = reinterpret_cast<const float4*>(sk_partial) + goff4 + lane;
        float4 g0 = gp4[0], g1 = gp4[stride4], g2 = gp4[2 * stride4], g3 = gp4[3 * stride4];
        float4 gv = make_float4(g0.x+g1.x+g2.x+g3.x, g0.y+g1.y+g2.y+g3.y, g0.z+g1.z+g2.z+g3.z, g0.w+g1.w+g2.w+g3.w);
        float4* dst4 = reinterpret_cast<float4*>(out + (size_t)m * MG_QDIM + (qh0 + r) * MG_HD + lane * 4);
        *dst4 = make_float4(
            (o0 * inv) * (1.0f / (1.0f + __expf(-gv.x))),
            (o1 * inv) * (1.0f / (1.0f + __expf(-gv.y))),
            (o2 * inv) * (1.0f / (1.0f + __expf(-gv.z))),
            (o3 * inv) * (1.0f / (1.0f + __expf(-gv.w))));
    }
}

template <int SPLITS>
__global__ void mg_attn_merge_gate_sk4_kernel(
    const float* __restrict__ split_ws,
    const float* __restrict__ sk_partial,
    float*       __restrict__ out,
    int          M)
{
    const int m = blockIdx.x, qh = blockIdx.y, lane = threadIdx.x;
    const float* base = split_ws + ((size_t)(m * MG_QH + qh) * SPLITS) * MG_ATTN_STRIDE;
    float gm = -1e30f;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * MG_ATTN_STRIDE + MG_HD]);
    }
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, gl = 0;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls <= 0.0f) continue;
        float w = __expf(base[s * MG_ATTN_STRIDE + MG_HD] - gm);
        gl += ls * w;
        float4 ov = *reinterpret_cast<const float4*>(base + s * MG_ATTN_STRIDE + lane * 4);
        o0 = fmaf(ov.x, w, o0); o1 = fmaf(ov.y, w, o1);
        o2 = fmaf(ov.z, w, o2); o3 = fmaf(ov.w, w, o3);
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t stride4 = ((size_t)M * MG_QKVG_DIM) >> 2;
    const size_t goff4 = ((size_t)m * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + qh * MG_HD) >> 2;
    const float4* gp4 = reinterpret_cast<const float4*>(sk_partial) + goff4 + lane;
    float4 g0 = gp4[0], g1 = gp4[stride4], g2 = gp4[2 * stride4], g3 = gp4[3 * stride4];
    float4 gv = make_float4(g0.x+g1.x+g2.x+g3.x, g0.y+g1.y+g2.y+g3.y, g0.z+g1.z+g2.z+g3.z, g0.w+g1.w+g2.w+g3.w);
    float4* dst4 = reinterpret_cast<float4*>(out + (size_t)m * MG_QDIM + qh * MG_HD + lane * 4);
    *dst4 = make_float4(
        (o0 * inv) * (1.0f / (1.0f + __expf(-gv.x))),
        (o1 * inv) * (1.0f / (1.0f + __expf(-gv.y))),
        (o2 * inv) * (1.0f / (1.0f + __expf(-gv.z))),
        (o3 * inv) * (1.0f / (1.0f + __expf(-gv.w))));
}

// Reads Q [0..4095], K [4096..4351], V [4352..4607] directly from fused qkvg [M, 8704]!
// Launch: grid(M, 36), block(64)
__global__ void mg_qk_norm_rope_write_swa_kernel(
    const float*   __restrict__ qkvg,
    const int*     __restrict__ pos0_dev,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const float* row = qkvg + (size_t)t * MG_QKVG_DIM;

    if (h >= 34) {
        int vh = h - 34;
        const float* vr = row + MG_QDIM + MG_KVDIM + vh * MG_HD;
        __nv_bfloat16* vd = v_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + vh * MG_HD;
        vd[i] = __float2bfloat16(vr[i]);
        vd[i + 64] = __float2bfloat16(vr[i + 64]);
        return;
    }

    __shared__ float ws[2];
    bool is_q = (h < 32);
    const float* src = is_q ? (row + h * MG_HD) : (row + MG_QDIM + (h - 32) * MG_HD);
    float x0 = src[i], x1 = src[i + 64];
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)MG_HD) + MG_RMS_EPS);
    if (is_q) rstd *= MG_QK_SCALE;
    float n0 = x0 * rstd, n1 = x1 * rstd;
    float s, c;
    mg_rope_sincos(pos, i, 500000.0f, s, c);
    float r0 = n0 * c - n1 * s;
    float r1 = n1 * c + n0 * s;
    if (is_q) {
        __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD;
        qd[i] = __float2bfloat16(r0); qd[i + 64] = __float2bfloat16(r1);
    } else {
        __nv_bfloat16* kd = k_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + (h - 32) * MG_HD;
        kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1);
    }
}

__global__ void mg_qk_norm_nope_write_global_fp8_kernel(
    const float*        __restrict__ qkvg,
    const int*          __restrict__ pos0_dev,
    __nv_bfloat16*      __restrict__ q_out,
    __nv_fp8_storage_t* __restrict__ k_cache,
    __nv_fp8_storage_t* __restrict__ v_cache,
    float*              __restrict__ k_scale,
    float*              __restrict__ v_scale)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const float* row = qkvg + (size_t)t * MG_QKVG_DIM;
    __shared__ float ws[2];

    if (h >= 34) {
        int vh = h - 34;
        const float* vr = row + MG_QDIM + MG_KVDIM + vh * MG_HD;
        float v0 = vr[i], v1 = vr[i + 64];
        float am = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float gmax = fmaxf(ws[0], ws[1]);
        float sc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
        float isc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
        __nv_fp8_storage_t* vd = v_cache + ((size_t)pos * MG_KVH + vh) * MG_HD;
        vd[i] = __nv_cvt_float_to_fp8(v0 * isc, __NV_SATFINITE, __NV_E4M3);
        vd[i + 64] = __nv_cvt_float_to_fp8(v1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) v_scale[(size_t)pos * MG_KVH + vh] = sc;
        return;
    }

    bool is_q = (h < 32);
    const float* src = is_q ? (row + h * MG_HD) : (row + MG_QDIM + (h - 32) * MG_HD);
    float x0 = src[i], x1 = src[i + 64];
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)MG_HD) + MG_RMS_EPS);
    if (is_q) {
        rstd *= MG_QK_SCALE;
        __nv_bfloat16* qd = q_out + (size_t)t * MG_QDIM + h * MG_HD;
        qd[i] = __float2bfloat16(x0 * rstd); qd[i + 64] = __float2bfloat16(x1 * rstd);
    } else {
        int kh = h - 32;
        float k0 = x0 * rstd, k1 = x1 * rstd;
        float am = warp_max_f32(fmaxf(fabsf(k0), fabsf(k1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float gmax = fmaxf(ws[0], ws[1]);
        float sc = (gmax > 0.0f) ? (gmax / 448.0f) : 1.0f;
        float isc = (gmax > 0.0f) ? (448.0f / gmax) : 0.0f;
        __nv_fp8_storage_t* kd = k_cache + ((size_t)pos * MG_KVH + kh) * MG_HD;
        kd[i] = __nv_cvt_float_to_fp8(k0 * isc, __NV_SATFINITE, __NV_E4M3);
        kd[i + 64] = __nv_cvt_float_to_fp8(k1 * isc, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) k_scale[(size_t)pos * MG_KVH + kh] = sc;
    }
}

// High-efficiency Shared-Memory Tile Global FP8 Flash-Decoding (64x KV reuse + uint4 vectorized FP8 loads!)
// Launch: grid(SPLITS, MG_KVH, 2 * m_tiles), block(256) -> 8 warps (8 Q-tokens) x 8 Q-heads = 64 Q-vectors per K/V load!
template <int SPLITS>
__launch_bounds__(256)
__global__ void mg_attn_global_fp8_smem_split_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const int*                 __restrict__ pos0_dev,
    float*                     __restrict__ split_ws,
    int                        M)
{
    const int split_id = blockIdx.x;
    const int kv_h     = blockIdx.y;
    const int q_half   = blockIdx.z & 1;   // 0..1 -> 8 Q heads per CTA (64x KV reuse!)
    const int m_tile   = blockIdx.z >> 1;
    const int tid      = threadIdx.x;
    const int q_local  = tid >> 5;
    const int lane     = tid & 31;
    const int q_idx    = m_tile * 8 + q_local;
    const int qh_base  = kv_h * 16 + q_half * 8;

    const int pos0 = *pos0_dev;
    const int hi_all = pos0 + M - 1;
    const int total_k = hi_all + 1;
    const int per = (total_k + SPLITS - 1) / SPLITS;
    const int k_begin = split_id * per;
    const int k_end = min(hi_all + 1, k_begin + per);

    if (k_begin >= k_end) {
        if (q_idx < M && lane == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
            }
        }
        return;
    }

    float qr[8][4];
    float mr[8];
    float lr[8];
    float oa[8][4] = {};
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        mr[r] = -1e30f; lr[r] = 0.0f;
        if (q_idx < M) {
            uint2 raw = *reinterpret_cast<const uint2*>(q + (size_t)q_idx * MG_QDIM + (qh_base + r) * MG_HD + lane * 4);
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            qr[r][0] = a.x * MG_ATTN_SCALE; qr[r][1] = a.y * MG_ATTN_SCALE;
            qr[r][2] = b.x * MG_ATTN_SCALE; qr[r][3] = b.y * MG_ATTN_SCALE;
        }
    }

    const int p_q = pos0 + min(q_idx, M - 1);
    __shared__ __half s_k[32][MG_HD];
    __shared__ __half s_v[32][MG_HD];
    __shared__ float  s_ks[32];
    __shared__ float  s_vs[32];
    const int ld_t = tid >> 3;        // 0..31 key index in tile
    const int ld_c = (tid & 7) << 4;  // 0..112 byte/elem offset (16 FP8 elems = uint4!)

    for (int p0 = k_begin; p0 < k_end; p0 += 32) {
        const int cnt = min(32, k_end - p0);
        if (ld_t < cnt) {
            const int p = p0 + ld_t;
            if (ld_c == 0) {
                s_ks[ld_t] = __ldg(k_sc + (size_t)p * MG_KVH + kv_h);
                s_vs[ld_t] = __ldg(v_sc + (size_t)p * MG_KVH + kv_h);
            }
            size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + ld_c;
            uint4 kb = *reinterpret_cast<const uint4*>(k_fp8 + base);
            uint4 vb = *reinterpret_cast<const uint4*>(v_fp8 + base);
            uint32_t k_w[4] = {kb.x, kb.y, kb.z, kb.w};
            uint32_t v_w[4] = {vb.x, vb.y, vb.z, vb.w};
            __half2* sk2 = reinterpret_cast<__half2*>(&s_k[ld_t][ld_c]);
            __half2* sv2 = reinterpret_cast<__half2*>(&s_v[ld_t][ld_c]);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(k_w[w] & 0xFFFFu), __NV_E4M3);
                __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(k_w[w] >> 16), __NV_E4M3);
                sk2[w * 2 + 0] = *reinterpret_cast<__half2*>(&kh0);
                sk2[w * 2 + 1] = *reinterpret_cast<__half2*>(&kh1);
                __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v_w[w] & 0xFFFFu), __NV_E4M3);
                __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(v_w[w] >> 16), __NV_E4M3);
                sv2[w * 2 + 0] = *reinterpret_cast<__half2*>(&vh0);
                sv2[w * 2 + 1] = *reinterpret_cast<__half2*>(&vh1);
            }
        }
        __syncthreads();
        if (q_idx < M) {
            const int tk_end = min(cnt, p_q - p0 + 1);
            for (int tk = 0; tk < tk_end; ++tk) {
                float ks = s_ks[tk], vs = s_vs[tk];
                uint2 kr = *reinterpret_cast<const uint2*>(&s_k[tk][lane * 4]);
                uint2 vr = *reinterpret_cast<const uint2*>(&s_v[tk][lane * 4]);
                float2 ka = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
                float2 kb = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
                float2 va = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
                float2 vb = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    float d = warp_sum_f32(fmaf(qr[r][0], ka.x, fmaf(qr[r][1], ka.y, fmaf(qr[r][2], kb.x, qr[r][3] * kb.y)))) * ks;
                    float mn = fmaxf(mr[r], d);
                    float al = (lr[r] == 0.0f) ? 0.0f : __expf(mr[r] - mn);
                    float w = __expf(d - mn);
                    float wv = w * vs;
                    lr[r] = fmaf(lr[r], al, w); mr[r] = mn;
                    oa[r][0] = fmaf(oa[r][0], al, wv * va.x); oa[r][1] = fmaf(oa[r][1], al, wv * va.y);
                    oa[r][2] = fmaf(oa[r][2], al, wv * vb.x); oa[r][3] = fmaf(oa[r][3], al, wv * vb.y);
                }
            }
        }
        __syncthreads();
    }

    if (q_idx < M) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
            *reinterpret_cast<float4*>(op + lane * 4) = make_float4(oa[r][0], oa[r][1], oa[r][2], oa[r][3]);
            if (lane == 0) { op[MG_HD] = mr[r]; op[MG_HD + 1] = lr[r]; }
        }
    }
}

template <bool IS_GLOBAL_FP8, int SPLITS>
__launch_bounds__(256)
__global__ void mg_attn_split_kernel(
    const __nv_bfloat16*       __restrict__ q,
    const __nv_bfloat16*       __restrict__ k_bf16,
    const __nv_bfloat16*       __restrict__ v_bf16,
    const __nv_fp8_storage_t*  __restrict__ k_fp8,
    const __nv_fp8_storage_t*  __restrict__ v_fp8,
    const float*               __restrict__ k_sc,
    const float*               __restrict__ v_sc,
    const int*                 __restrict__ pos0_dev,
    float*                     __restrict__ split_ws,
    int                        M)
{
    const int split_id = blockIdx.x;
    const int kv_h     = blockIdx.y;
    const int q_grp    = blockIdx.z & 3;
    const int m_tile   = blockIdx.z >> 2;
    const int q_local  = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int q_idx    = m_tile * 8 + q_local;
    const int qh_base  = kv_h * 16 + q_grp * 4;
    if (q_idx >= M) return;

    const int pos0 = *pos0_dev;
    const int hi_all = pos0 + M - 1;
    const int lo_all = IS_GLOBAL_FP8 ? 0 : max(0, pos0 - (MG_SWA_WIN - 1));
    const int total_k = hi_all - lo_all + 1;
    const int per = (total_k + SPLITS - 1) / SPLITS;
    const int k_begin = lo_all + split_id * per;
    const int k_end = min(hi_all + 1, k_begin + per);

    if (k_begin >= k_end) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
            }
        }
        return;
    }

    const int p_q = pos0 + q_idx;
    const int my_lo = IS_GLOBAL_FP8 ? 0 : max(0, p_q - (MG_SWA_WIN - 1));
    const int my_hi = p_q;

    float qr[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint2 raw = *reinterpret_cast<const uint2*>(q + (size_t)q_idx * MG_QDIM + (qh_base + r) * MG_HD + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        qr[r][0] = a.x * MG_ATTN_SCALE; qr[r][1] = a.y * MG_ATTN_SCALE;
        qr[r][2] = b.x * MG_ATTN_SCALE; qr[r][3] = b.y * MG_ATTN_SCALE;
    }

    float mr[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lr[4] = {0, 0, 0, 0};
    float oa[4][4] = {};

    const int lo = max(k_begin, my_lo);
    const int hi = min(k_end, my_hi + 1);
    for (int p = lo; p < hi; ++p) {
        float kf0, kf1, kf2, kf3, vf0, vf1, vf2, vf3;
        if constexpr (IS_GLOBAL_FP8) {
            size_t base = ((size_t)p * MG_KVH + kv_h) * MG_HD + lane * 4;
            float ks = __ldg(k_sc + (size_t)p * MG_KVH + kv_h);
            float vs = __ldg(v_sc + (size_t)p * MG_KVH + kv_h);
            uint32_t kb = *reinterpret_cast<const uint32_t*>(k_fp8 + base);
            uint32_t vb = *reinterpret_cast<const uint32_t*>(v_fp8 + base);
            __half2_raw kh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb & 0xFFFFu), __NV_E4M3);
            __half2_raw kh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(kb >> 16), __NV_E4M3);
            float2 k02 = __half22float2(*reinterpret_cast<__half2*>(&kh0));
            float2 k12 = __half22float2(*reinterpret_cast<__half2*>(&kh1));
            kf0 = k02.x * ks; kf1 = k02.y * ks; kf2 = k12.x * ks; kf3 = k12.y * ks;
            __half2_raw vh0 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb & 0xFFFFu), __NV_E4M3);
            __half2_raw vh1 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(vb >> 16), __NV_E4M3);
            float2 v02 = __half22float2(*reinterpret_cast<__half2*>(&vh0));
            float2 v12 = __half22float2(*reinterpret_cast<__half2*>(&vh1));
            vf0 = v02.x * vs; vf1 = v02.y * vs; vf2 = v12.x * vs; vf3 = v12.y * vs;
        } else {
            int slot = p & MG_SWA_MASK;
            uint2 kr = *reinterpret_cast<const uint2*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lane * 4);
            uint2 vr = *reinterpret_cast<const uint2*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + lane * 4);
            float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
            float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
            float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
            float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
            kf0 = ka.x; kf1 = ka.y; kf2 = kb.x; kf3 = kb.y;
            vf0 = va.x; vf1 = va.y; vf2 = vb.x; vf3 = vb.y;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float d = warp_sum_f32(fmaf(qr[r][0], kf0, fmaf(qr[r][1], kf1, fmaf(qr[r][2], kf2, qr[r][3] * kf3))));
            float mn = fmaxf(mr[r], d);
            float al = (lr[r] == 0.0f) ? 0.0f : __expf(mr[r] - mn);
            float w = __expf(d - mn);
            lr[r] = fmaf(lr[r], al, w); mr[r] = mn;
            oa[r][0] = fmaf(oa[r][0], al, w * vf0); oa[r][1] = fmaf(oa[r][1], al, w * vf1);
            oa[r][2] = fmaf(oa[r][2], al, w * vf2); oa[r][3] = fmaf(oa[r][3], al, w * vf3);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
        *reinterpret_cast<float4*>(op + lane * 4) = make_float4(oa[r][0], oa[r][1], oa[r][2], oa[r][3]);
        if (lane == 0) { op[MG_HD] = mr[r]; op[MG_HD + 1] = lr[r]; }
    }
}

template <int SPLITS>
__global__ void mg_attn_merge_gate_from_qkvg_kernel(
    const float* __restrict__ split_ws,
    const float* __restrict__ qkvg,     // gate slice starts at +4608!
    float*       __restrict__ out)
{
    const int m = blockIdx.x, qh = blockIdx.y, lane = threadIdx.x;
    const float* base = split_ws + ((size_t)(m * MG_QH + qh) * SPLITS) * MG_ATTN_STRIDE;
    float gm = -1e30f;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * MG_ATTN_STRIDE + MG_HD]);
    }
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, gl = 0;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls <= 0.0f) continue;
        float w = __expf(base[s * MG_ATTN_STRIDE + MG_HD] - gm);
        gl += ls * w;
        float4 ov = *reinterpret_cast<const float4*>(base + s * MG_ATTN_STRIDE + lane * 4);
        o0 = fmaf(ov.x, w, o0); o1 = fmaf(ov.y, w, o1);
        o2 = fmaf(ov.z, w, o2); o3 = fmaf(ov.w, w, o3);
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    float* dst = out + (size_t)m * MG_QDIM + qh * MG_HD + lane * 4;
    float4 gv = *reinterpret_cast<const float4*>(qkvg + (size_t)m * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + qh * MG_HD + lane * 4);
    dst[0] = (o0 * inv) * (1.0f / (1.0f + __expf(-gv.x)));
    dst[1] = (o1 * inv) * (1.0f / (1.0f + __expf(-gv.y)));
    dst[2] = (o2 * inv) * (1.0f / (1.0f + __expf(-gv.z)));
    dst[3] = (o3 * inv) * (1.0f / (1.0f + __expf(-gv.w)));
}
