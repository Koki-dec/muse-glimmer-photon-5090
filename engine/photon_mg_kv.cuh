#pragma once
#include "attention.cuh"
#include <cuda_fp16.h>
#include <cstdint>

// ============================================================================
// PHOTON-gamma KV Cache for Muse Glimmer 1.5 (13 Global Full-Attention Layers)
// - Softmax shift-invariant Key Centering (mu per layer, kv_head)
// - R = H_128 * D (Rademacher + 0-smem FWHT_128) orthogonal rotation
// - Asymmetric Gaussian Lloyd-Max: TQ4-K (66 B/head) + TQ3-V (50 B/head)
// - O(1) rotated-BF16 Exact-Edge protection (sink=4 + recent=64 ring)
// - Centered int8 Block-Mean (BLOCK=16, 130 B/blk/head) + O(N) dp4a 2-stage scan
// - Inverse rotation R^T applied ONCE per (m, qh) inside merge_gate kernel
// ============================================================================

static constexpr int PH_BLK            = 16;
static constexpr int PH_ES             = 4;     // exact sink tokens in BF16
static constexpr int PH_ER             = 64;    // exact recent ring (power of 2!)
static constexpr int PH_CAP            = PH_ES + PH_ER; // 68 slots/head/layer
static constexpr int PH_SINK_BLK       = 4;     // first 64 tokens always attended
static constexpr int PH_RECENT_BLK     = 16;    // last 256 tokens always attended
static constexpr int PH_MAX_TOP_BLK    = 16384;
static constexpr int PH_MAX_SEL_BLK    = PH_SINK_BLK + PH_RECENT_BLK + PH_MAX_TOP_BLK;
static constexpr int PH_K_BYTES        = 64;    // 128 * 4-bit
static constexpr int PH_V_BYTES        = 48;    // 128 * 3-bit (32B lo + 16B hi)
static constexpr float PH_NORM_128     = 0.08838834764831844f; // 1 / sqrt(128)

__device__ __forceinline__ int ph_edge_slot(int p) {
    return (p < PH_ES) ? p : (PH_ES + ((p - PH_ES) & (PH_ER - 1)));
}

__device__ __forceinline__ float ph_rademacher_sign(int dim) {
    uint32_t h = (uint32_t(dim) * 0x9E3779B1u) ^ 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return ((h >> 16) & 1u) ? -1.0f : 1.0f;
}

struct PhVec128 {
    static constexpr int N = 4;
    float x[N];

    __device__ __forceinline__ int lane() const { return threadIdx.x & 31; }
    __device__ __forceinline__ int dim(int i) const { return (threadIdx.x & 31) * N + i; }

    template <typename T>
    __device__ __forceinline__ void load(const T* p) {
        int d = (threadIdx.x & 31) * N;
        #pragma unroll
        for (int i = 0; i < N; ++i) x[i] = (float)p[d + i];
    }
    __device__ __forceinline__ void load_bf16(const __nv_bfloat16* p) {
        int d = (threadIdx.x & 31) * N;
        #pragma unroll
        for (int i = 0; i < N; ++i) x[i] = __bfloat162float(p[d + i]);
    }
    __device__ __forceinline__ void store_f32(float* p) const {
        *reinterpret_cast<float4*>(p + (threadIdx.x & 31) * N) = make_float4(x[0], x[1], x[2], x[3]);
    }
    __device__ __forceinline__ void store_bf16(__nv_bfloat16* p) const {
        int d = (threadIdx.x & 31) * N;
        #pragma unroll
        for (int i = 0; i < N; ++i) p[d + i] = __float2bfloat16(x[i]);
    }
    __device__ __forceinline__ float dot(const PhVec128& o) const {
        float r = x[0] * o.x[0] + x[1] * o.x[1] + x[2] * o.x[2] + x[3] * o.x[3];
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) r += __shfl_xor_sync(0xffffffffu, r, s);
        return r;
    }
    __device__ __forceinline__ void rotate(bool inverse = false) {
        const int ln = lane();
        if (!inverse) {
            #pragma unroll
            for (int i = 0; i < N; ++i) x[i] *= ph_rademacher_sign(ln * N + i);
        }
        // In-register FWHT-4
        #pragma unroll
        for (int s = 1; s < N; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                if (!(i & s)) {
                    float a = x[i], b = x[i + s];
                    x[i] = a + b; x[i + s] = a - b;
                }
            }
        }
        // Cross-lane FWHT-32
        #pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            #pragma unroll
            for (int i = 0; i < N; ++i) {
                float a = x[i];
                x[i] = __shfl_xor_sync(0xffffffffu, a, s) + ((ln & s) ? -a : a);
            }
        }
        if (inverse) {
            #pragma unroll
            for (int i = 0; i < N; ++i) x[i] *= PH_NORM_128 * ph_rademacher_sign(ln * N + i);
        } else {
            #pragma unroll
            for (int i = 0; i < N; ++i) x[i] *= PH_NORM_128;
        }
    }
    __device__ __forceinline__ void encode_tq4(uint8_t* p, half* scale_out) const {
        const int ln = lane();
        float sc = sqrtf(dot(*this) * (1.0f / 128.0f)) + 1e-6f;
        if (ln == 0) *scale_out = __float2half(sc);
        float isc = 1.0f / sc;
        unsigned word = 0;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float u = x[i] * isc, a = fabsf(u);
            unsigned m = (a >= 0.2582f) + (a >= 0.5224f) + (a >= 0.7996f) + (a >= 1.0993f)
                       + (a >= 1.4371f) + (a >= 1.8435f) + (a >= 2.4008f);
            word |= (m + (u >= 0.0f ? 8u : 0u)) << (4 * i);
        }
        reinterpret_cast<uint16_t*>(p)[ln] = (uint16_t)word;
    }
    __device__ __forceinline__ void decode_tq4(const uint8_t* p, half sc_h) {
        const int ln = lane();
        unsigned word = reinterpret_cast<const uint16_t*>(p)[ln];
        float sc = __half2float(sc_h);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            unsigned u = word >> (4 * i), m = u & 7u;
            float c = (m < 4u) ? ((m < 2u) ? (m ? 0.3881f : 0.1284f) : ((m == 2u) ? 0.6568f : 0.9424f))
                               : ((m < 6u) ? ((m == 4u) ? 1.2562f : 1.6180f) : ((m == 6u) ? 2.0690f : 2.7326f));
            x[i] = ((u & 8u) ? c : -c) * sc;
        }
    }
    __device__ __forceinline__ void encode_tq3(uint8_t* p, half* scale_out) const {
        const int ln = lane();
        float sc = sqrtf(dot(*this) * (1.0f / 128.0f)) + 1e-6f;
        if (ln == 0) *scale_out = __float2half(sc);
        float isc = 1.0f / sc;
        unsigned lo = 0, hi = 0;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            float u = x[i] * isc, a = fabsf(u);
            lo |= (unsigned)((a >= 0.50055f) + (a >= 1.04995f) + (a >= 1.74795f)) << (2 * i);
            hi |= (unsigned)(u >= 0.0f) << i;
        }
        p[ln] = (uint8_t)lo;
        hi |= __shfl_down_sync(0xffffffffu, hi, 1) << 4;
        if ((ln & 1) == 0) p[32 + (ln >> 1)] = (uint8_t)hi;
    }
    __device__ __forceinline__ void decode_tq3(const uint8_t* p, half sc_h) {
        const int ln = lane();
        unsigned lo = p[ln];
        unsigned hi = ((unsigned)p[32 + (ln >> 1)] >> ((ln & 1) * 4)) & 0xFu;
        float sc = __half2float(sc_h);
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            unsigned m = (lo >> (2 * i)) & 3u;
            float c = (m < 2u) ? (m ? 0.7560053f : 0.2450942f) : ((m == 2u) ? 1.3439093f : 2.1519927f);
            x[i] = (((hi >> i) & 1u) ? c : -c) * sc;
        }
    }
};

struct MgPhotonLayer {
    float*         mu = nullptr;    // [MG_KVH * 128]
    uint8_t*       k4 = nullptr;    // [MG_KVH * max_ctx * 64]
    half*          ks = nullptr;    // [MG_KVH * max_ctx]
    uint8_t*       v3 = nullptr;    // [MG_KVH * max_ctx * 48]
    half*          vs = nullptr;    // [MG_KVH * max_ctx]
    int8_t*        kblk = nullptr;  // [MG_KVH * n_blk_max * 128]
    half*          kblks = nullptr; // [MG_KVH * n_blk_max]
    __nv_bfloat16* ek = nullptr;    // [MG_KVH * PH_CAP * 128]
    __nv_bfloat16* ev = nullptr;    // [MG_KVH * PH_CAP * 128]
    int*           ep = nullptr;    // [PH_CAP]
    int            max_ctx = 0;
    int            n_blk_max = 0;
};

struct MgPhotonKvTable {
    __nv_bfloat16* swa_k[MG_LAYERS];
    __nv_bfloat16* swa_v[MG_LAYERS];
    __nv_bfloat16* tree_sk[MG_LAYERS];
    __nv_bfloat16* tree_sv[MG_LAYERS];
    __nv_bfloat16* tree_gk[MG_LAYERS];  // rotated BF16 [M, KVH, 128]
    __nv_bfloat16* tree_gv[MG_LAYERS];  // rotated BF16 [M, KVH, 128]
    MgPhotonLayer  ph[MG_LAYERS];
};

// Step 0 (pos0 == 0 only): compute Key Centering mean mu[kh] across chunk [0..M-1] and clear ep[]
// Launch: grid(MG_KVH), block(32)
template <int SK>
__global__ void mg_photon_init_mu_kernel(
    const float* __restrict__ sk_partial,
    const int*   __restrict__ pos0_dev,
    MgPhotonLayer pl,
    int M)
{
    if (*pos0_dev != 0) return;
    const int kh = blockIdx.x, ln = threadIdx.x;
    if (kh == 0) {
        for (int s = ln; s < PH_CAP; s += 32) pl.ep[s] = -1;
    }
    if (M < 0) return; // skip mu init when negative (no-mu mode)
    const size_t stride = (size_t)M * MG_QKVG_DIM;
    PhVec128 acc{};
    for (int t = 0; t < M; ++t) {
        const float* row = sk_partial + (size_t)t * MG_QKVG_DIM + MG_QDIM + kh * MG_HD;
        PhVec128 kv;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int off = ln * 4 + i;
            float v = row[off];
            #pragma unroll
            for (int s = 1; s < SK; ++s) v += row[(size_t)s * stride + off];
            kv.x[i] = v;
        }
        float ss = kv.dot(kv);
        float rstd = rsqrtf(ss * (1.0f / 128.0f) + MG_RMS_EPS);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc.x[i] += kv.x[i] * rstd;
    }
    float inv_m = 1.0f / (float)M;
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc.x[i] *= inv_m;
    acc.store_f32(pl.mu + kh * MG_HD);
}

// QK-Norm (NoPE) + rotate Q -> ws_qrot[M, 32, 128] + int8 Q -> ws_q_i8[M, 32, 128], ws_q_sc[M, 32]
// + Key-Center/Rotate K -> TQ4-K + Exact-Edge (if !IS_TREE) OR tree_gk (if IS_TREE)
// + Rotate V -> TQ3-V + Exact-Edge (if !IS_TREE) OR tree_gv (if IS_TREE)
// Launch: grid(M, 36), block(32) — 1 warp per head!
template <int SK, bool IS_TREE>
__global__ void mg_qk_norm_nope_photon_sk_kernel(
    const float*   __restrict__ sk_partial,
    const int*     __restrict__ pos0_dev,
    float*         __restrict__ qrot_out,
    int8_t*        __restrict__ qi8_out,
    float*         __restrict__ qsc_out,
    MgPhotonLayer  pl,
    __nv_bfloat16* __restrict__ tree_gk,
    __nv_bfloat16* __restrict__ tree_gv,
    int M,
    __nv_bfloat16* __restrict__ qrot_bf16_out = nullptr)
{
    const int t = blockIdx.x, h = blockIdx.y, ln = threadIdx.x;
    const size_t stride = (size_t)M * MG_QKVG_DIM;
    const float* row = sk_partial + (size_t)t * MG_QKVG_DIM;

    auto load_vec = [&](size_t base, PhVec128& out) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            size_t off = base + ln * 4 + i;
            float v = row[off];
            #pragma unroll
            for (int s = 1; s < SK; ++s) v += row[(size_t)s * stride + off];
            out.x[i] = v;
        }
    };

    if (h < 32) {
        // Query: RMSNorm * MG_QK_SCALE -> rotate -> float + optional bf16 + int8 (for dp4a block scoring)
        PhVec128 q; load_vec((size_t)h * MG_HD, q);
        float rstd = rsqrtf(q.dot(q) * (1.0f / 128.0f) + MG_RMS_EPS) * MG_QK_SCALE;
        #pragma unroll
        for (int i = 0; i < 4; ++i) q.x[i] *= rstd;
        q.rotate(false);
        size_t qoff = (size_t)(t * MG_QH + h) * MG_HD;
        q.store_f32(qrot_out + qoff);
        if (qrot_bf16_out) q.store_bf16(qrot_bf16_out + qoff);
        float am = fmaxf(fmaxf(fabsf(q.x[0]), fabsf(q.x[1])), fmaxf(fabsf(q.x[2]), fabsf(q.x[3])));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        float sc = fmaxf(am * (1.0f / 127.0f), 1e-6f);
        float isc = 1.0f / sc;
        int8_t* dst = qi8_out + qoff + ln * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = (int8_t)max(-127, min(127, __float2int_rn(q.x[i] * isc)));
        if (ln == 0) qsc_out[t * MG_QH + h] = sc;
        return;
    }

    if (h < 34) {
        int kh = h - 32;
        PhVec128 k, mu;
        load_vec(MG_QDIM + (size_t)kh * MG_HD, k);
        float rstd = rsqrtf(k.dot(k) * (1.0f / 128.0f) + MG_RMS_EPS);
        mu.load(pl.mu + kh * MG_HD);
        #pragma unroll
        for (int i = 0; i < 4; ++i) k.x[i] = k.x[i] * rstd - mu.x[i];
        k.rotate(false);
        if constexpr (IS_TREE) {
            k.store_bf16(tree_gk + ((size_t)t * MG_KVH + kh) * MG_HD);
        } else {
            int pos = *pos0_dev + t;
            size_t tok = (size_t)kh * pl.max_ctx + pos;
            k.encode_tq4(pl.k4 + tok * PH_K_BYTES, pl.ks + tok);
            int eslot = ph_edge_slot(pos);
            k.store_bf16(pl.ek + ((size_t)kh * PH_CAP + eslot) * MG_HD);
            if (kh == 0 && ln == 0) pl.ep[eslot] = pos;
        }
        return;
    }

    // Value: rotate -> TQ3-V + Exact-Edge or tree_gv
    int vh = h - 34;
    PhVec128 v;
    load_vec(MG_QDIM + MG_KVDIM + (size_t)vh * MG_HD, v);
    v.rotate(false);
    if constexpr (IS_TREE) {
        v.store_bf16(tree_gv + ((size_t)t * MG_KVH + vh) * MG_HD);
    } else {
        int pos = *pos0_dev + t;
        size_t tok = (size_t)vh * pl.max_ctx + pos;
        v.encode_tq3(pl.v3 + tok * PH_V_BYTES, pl.vs + tok);
        int eslot = ph_edge_slot(pos);
        v.store_bf16(pl.ev + ((size_t)vh * PH_CAP + eslot) * MG_HD);
    }
}

// Recompute int8 Block-Mean for every block touched by [pos0, pos0 + count)
// Launch: grid(MG_KVH, max_blocks_touched), block(32)
__global__ void mg_photon_update_blk_mean_kernel(
    MgPhotonLayer pl,
    const int* __restrict__ pos0_dev,
    int count)
{
    const int kh = blockIdx.x, b_rel = blockIdx.y, ln = threadIdx.x;
    const int pos0 = *pos0_dev;
    const int end = pos0 + count;
    const int b0 = pos0 / PH_BLK;
    const int b = b0 + b_rel;
    if (b * PH_BLK >= end || b >= pl.n_blk_max) return;
    int p_hi = min(end, (b + 1) * PH_BLK);
    int p_lo = b * PH_BLK;
    int n = p_hi - p_lo;
    if (n <= 0) return;

    PhVec128 acc{}, x;
    size_t head_base = (size_t)kh * pl.max_ctx;
    for (int p = p_lo; p < p_hi; ++p) {
        size_t tok = head_base + p;
        x.decode_tq4(pl.k4 + tok * PH_K_BYTES, pl.ks[tok]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc.x[i] += x.x[i];
    }
    float inv_n = 1.0f / (float)n;
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { acc.x[i] *= inv_n; am = fmaxf(am, fabsf(acc.x[i])); }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
    float sc = fmaxf(am * (1.0f / 127.0f), 1e-6f);
    float isc = 1.0f / sc;
    size_t j = (size_t)kh * pl.n_blk_max + b;
    if (ln == 0) pl.kblks[j] = __float2half(sc);
    int8_t* dst = pl.kblk + j * MG_HD + ln * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = (int8_t)max(-127, min(127, __float2int_rn(acc.x[i] * isc)));
}

// Fast int8 dp4a block scoring over [PH_SINK_BLK .. n_blocks - PH_RECENT_BLK)
// Launch: grid(MG_KVH, 64), block(256) (stride = 16,384 blocks/CTA -> 65,536 blocks = 4 iters/thread!)
__global__ void mg_photon_score_blocks_kernel(
    MgPhotonLayer pl,
    const int8_t* __restrict__ qi8,
    const float*  __restrict__ qsc,
    const int*    __restrict__ pos0_dev,
    float*        __restrict__ scores_out, // [MG_KVH * n_blk_max]
    int M,
    int top_blk,
    int min_sparse_blk)
{
    const int kh = blockIdx.x;
    const int end = *pos0_dev + M;
    const int n_blocks = (end + PH_BLK - 1) / PH_BLK;
    if (top_blk <= 0 || n_blocks <= min_sparse_blk || n_blocks <= PH_SINK_BLK + PH_RECENT_BLK + top_blk) return;

    const int lo = PH_SINK_BLK;
    const int hi = n_blocks - PH_RECENT_BLK;
    const int tid = threadIdx.x;
    const int step = gridDim.y * blockDim.x;
    const int q_base_h = kh * 16; // 16 Q heads per KV head

    // Cache qsc[M * 16] isn't needed in smem for M<=64 if we read L1, or keep M_sample <= 8 representative + anchor?
    // Score across ALL M queries? Wait: M=48 * 16 = 768 rows * 32 dp4a = 24,576 ops/blk. At 65K blks = 1.6 Gops (0.05 ms on RTX 5090!)
    // To stay super light at 1M, tile queries by 4 or use max over all Q heads of (root + every stride-th query if M>16, else all M).
    // Even better: score all valid queries for M<=16, and for tree M>16 score first 16 + every 2nd (still covers root+high-prob branches!).
    int q_stride = (M <= 16) ? 1 : ((M <= 32) ? 2 : 4);
    const int32_t* q32 = reinterpret_cast<const int32_t*>(qi8);

    for (int b = lo + blockIdx.y * blockDim.x + tid; b < hi; b += step) {
        size_t j = (size_t)kh * pl.n_blk_max + b;
        const int32_t* k32 = reinterpret_cast<const int32_t*>(pl.kblk + j * MG_HD);
        int32_t kv[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) kv[i] = k32[i];

        float best = -1e30f;
        for (int m = 0; m < M; m += q_stride) {
            #pragma unroll 4
            for (int r = 0; r < 16; ++r) {
                int qh = q_base_h + r;
                const int32_t* qp = q32 + (size_t)(m * MG_QH + qh) * 32;
                int acc = 0;
                #pragma unroll
                for (int i = 0; i < 32; ++i) acc = __dp4a(qp[i], kv[i], acc);
                float val = (float)acc * qsc[m * MG_QH + qh];
                if (val > best) best = val;
            }
        }
        scores_out[j] = best * __half2float(pl.kblks[j]);
    }
}

// O(N) single-CTA 256-bin histogram top-K block selector! Guaranteed exact top_blk interior blocks!
// Launch: grid(MG_KVH), block(256)
__global__ void mg_photon_select_blocks_kernel(
    MgPhotonLayer pl,
    const float* __restrict__ scores,
    const int*   __restrict__ pos0_dev,
    int*         __restrict__ sel_ids, // [MG_KVH * PH_MAX_SEL_BLK]
    int M,
    int top_blk,
    int min_sparse_blk)
{
    const int kh = blockIdx.x, tid = threadIdx.x;
    const int end = *pos0_dev + M;
    const int n_blocks = (end + PH_BLK - 1) / PH_BLK;
    if (top_blk <= 0 || n_blocks <= min_sparse_blk || n_blocks <= PH_SINK_BLK + PH_RECENT_BLK + top_blk) return;

    int* out = sel_ids + (size_t)kh * PH_MAX_SEL_BLK;
    const float* sc = scores + (size_t)kh * pl.n_blk_max;
    const int lo = PH_SINK_BLK;
    const int hi = n_blocks - PH_RECENT_BLK;

    for (int i = tid; i < PH_SINK_BLK; i += 256) out[i] = i;
    for (int i = tid; i < PH_RECENT_BLK; i += 256) out[PH_SINK_BLK + top_blk + i] = hi + i;

    __shared__ float s_min[256], s_max[256];
    __shared__ int s_hist[256];
    __shared__ int s_cut_bin, s_above_cnt, s_tie_pos, s_rem;
    __shared__ float s_gmin, s_inv_span;

    float lmin = 1e30f, lmax = -1e30f;
    for (int b = lo + tid; b < hi; b += 256) {
        float x = sc[b];
        lmin = fminf(lmin, x);
        lmax = fmaxf(lmax, x);
    }
    s_min[tid] = lmin; s_max[tid] = lmax; s_hist[tid] = 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + s]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        float gmin = s_min[0], gmax = s_max[0];
        s_gmin = gmin;
        s_inv_span = (gmax > gmin + 1e-9f) ? (255.0f / (gmax - gmin)) : 0.0f;
        s_above_cnt = 0;
        s_tie_pos = 0;
    }
    __syncthreads();

    if (s_inv_span == 0.0f) {
        for (int i = tid; i < top_blk; i += 256) out[PH_SINK_BLK + i] = lo + i;
        return;
    }
    float gmin = s_gmin, inv_sp = s_inv_span;
    for (int b = lo + tid; b < hi; b += 256) {
        int bin = min(255, max(0, (int)((sc[b] - gmin) * inv_sp)));
        atomicAdd(&s_hist[bin], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, cut = 0;
        for (int bin = 255; bin >= 0; --bin) {
            int c = s_hist[bin];
            if (acc + c >= top_blk) { cut = bin; break; }
            acc += c;
        }
        s_cut_bin = cut;
        s_above_cnt = 0;
        s_rem = top_blk - acc;
    }
    __syncthreads();
    int cut = s_cut_bin, rem = s_rem;
    int above_base = top_blk - rem;
    for (int b = lo + tid; b < hi; b += 256) {
        int bin = min(255, max(0, (int)((sc[b] - gmin) * inv_sp)));
        if (bin > cut) {
            int pos = atomicAdd(&s_above_cnt, 1);
            out[PH_SINK_BLK + pos] = b;
        } else if (bin == cut) {
            int pos = atomicAdd(&s_tie_pos, 1);
            if (pos < rem) out[PH_SINK_BLK + above_base + pos] = b;
        }
    }
}

// Unified PHOTON-gamma Global Attention (Full Scan OR 2-Stage Sparse Block-Mean!)
// Block: 256 threads (8 warps = 8 Q-tokens in M_TILE=8), each warp owns Q_GRP=4 Q-heads!
// Shared memory: 16 decoded K/V vectors per block in float (16 KB total) -> 32x total KV reuse!
// Grid: dim3(SPLITS, MG_KVH * 4, m_tiles8)
template <bool IS_TREE, int SPLITS>
__launch_bounds__(256)
__global__ void mg_attn_photon_split_kernel(
    const float*        __restrict__ qrot,      // [M, 32, 128]
    MgPhotonLayer       pl,
    const __nv_bfloat16* __restrict__ tree_gk,  // [M, 2, 128] (rotated)
    const __nv_bfloat16* __restrict__ tree_gv,  // [M, 2, 128] (rotated)
    const int*          __restrict__ pos0_dev,
    const int*          __restrict__ tree_depth,
    const uint64_t*     __restrict__ tree_mask,
    const int*          __restrict__ sel_ids,   // [2, PH_MAX_SEL_BLK]
    float*              __restrict__ split_ws,  // [M, 32, SPLITS, 132]
    int                 M,
    int                 top_blk,
    int                 min_sparse_blk)
{
    const int split_id = blockIdx.x;
    const int kh       = blockIdx.y >> 2;
    const int qg       = blockIdx.y & 3;         // 0..3 -> 4 Q-heads per warp
    const int m_base   = blockIdx.z * 8;
    const int wid      = threadIdx.x >> 5;       // 0..7 -> 1 token in m_tile8
    const int ln       = threadIdx.x & 31;
    const int q_idx    = m_base + wid;
    const bool valid_q = (q_idx < M);

    const int pos0     = *pos0_dev;
    const int total_h  = IS_TREE ? pos0 : (pos0 + M);
    const int n_blocks = (total_h + PH_BLK - 1) / PH_BLK;
    const bool sparse  = (top_blk > 0) && (n_blocks > min_sparse_blk) && (n_blocks > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
    const int nb       = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : n_blocks;
    const int* my_ids  = sel_ids + (size_t)kh * PH_MAX_SEL_BLK;

    const int p_q      = valid_q ? (IS_TREE ? (pos0 + tree_depth[q_idx]) : (pos0 + q_idx)) : -1;
    const int vis_end  = IS_TREE ? pos0 : (pos0 + M);
    const uint64_t mask = (IS_TREE && valid_q) ? tree_mask[q_idx] : 0ULL;

    const int qh0 = kh * 16 + qg * 4;
    PhVec128 q[4];
    float o0[4] = {}, o1[4] = {}, o2[4] = {}, o3[4] = {};
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (valid_q) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) q[r].load(qrot + (size_t)(q_idx * MG_QH + qh0 + r) * MG_HD);
    }

    __shared__ float s_k[PH_BLK][MG_HD];
    __shared__ float s_v[PH_BLK][MG_HD];
    __shared__ int   s_pos[PH_BLK];
    __shared__ int   s_ep[PH_CAP];
    if (threadIdx.x < PH_CAP) s_ep[threadIdx.x] = pl.ep[threadIdx.x];
    __syncthreads();

    const size_t head_base = (size_t)kh * pl.max_ctx;
    const size_t edge_base = (size_t)kh * PH_CAP;

    for (int bi = split_id; bi < nb; bi += SPLITS) {
        int b = sparse ? my_ids[bi] : bi;
        int p0 = b * PH_BLK;
        // Collaborative decode of up to 16 tokens using the 8 warps (2 tokens/warp!)
        for (int sub = wid; sub < PH_BLK; sub += 8) {
            int p = p0 + sub;
            if (p < total_h) {
                bool edge = (p < PH_ES) || ((vis_end - 1 - p) < PH_ER);
                int eslot = edge ? ph_edge_slot(p) : 0;
                PhVec128 kv, vv;
                if (edge && s_ep[eslot] == p) {
                    kv.load_bf16(pl.ek + (edge_base + eslot) * MG_HD);
                    vv.load_bf16(pl.ev + (edge_base + eslot) * MG_HD);
                } else {
                    size_t tok = head_base + p;
                    kv.decode_tq4(pl.k4 + tok * PH_K_BYTES, pl.ks[tok]);
                    vv.decode_tq3(pl.v3 + tok * PH_V_BYTES, pl.vs[tok]);
                }
                kv.store_f32(&s_k[sub][0]);
                vv.store_f32(&s_v[sub][0]);
                if (ln == 0) s_pos[sub] = p;
            } else {
                if (ln == 0) s_pos[sub] = -1;
            }
        }
        __syncthreads();

        if (valid_q) {
            const int d0 = ln * 4;
            for (int sub = 0; sub < PH_BLK; ++sub) {
                int p = s_pos[sub];
                if (p < 0 || (!IS_TREE && p > p_q)) continue;
                float4 kv = *reinterpret_cast<const float4*>(&s_k[sub][d0]);
                float4 vv = *reinterpret_cast<const float4*>(&s_v[sub][d0]);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float dot = q[r].x[0] * kv.x + q[r].x[1] * kv.y + q[r].x[2] * kv.z + q[r].x[3] * kv.w;
                    #pragma unroll
                    for (int s = 16; s > 0; s >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, s);
                    float sc = dot * MG_ATTN_SCALE;
                    float nm = fmaxf(m_max[r], sc);
                    float a = __expf(m_max[r] - nm), w = __expf(sc - nm);
                    l_sum[r] = l_sum[r] * a + w;
                    m_max[r] = nm;
                    o0[r] = fmaf(vv.x, w, o0[r] * a);
                    o1[r] = fmaf(vv.y, w, o1[r] * a);
                    o2[r] = fmaf(vv.z, w, o2[r] * a);
                    o3[r] = fmaf(vv.w, w, o3[r] * a);
                }
            }
        }
        __syncthreads();
    }

    // Tree scratch tokens [0..M) — processed ONCE on split_id == SPLITS - 1
    if constexpr (IS_TREE) {
        if (valid_q && split_id == SPLITS - 1) {
            const int d0 = ln * 4;
            for (int t = 0; t < M; ++t) {
                if (!((mask >> t) & 1ULL)) continue;
                PhVec128 kv, vv;
                kv.load_bf16(tree_gk + ((size_t)t * MG_KVH + kh) * MG_HD);
                vv.load_bf16(tree_gv + ((size_t)t * MG_KVH + kh) * MG_HD);
                (void)d0;
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float sc = q[r].dot(kv) * MG_ATTN_SCALE;
                    float nm = fmaxf(m_max[r], sc);
                    float a = __expf(m_max[r] - nm), w = __expf(sc - nm);
                    l_sum[r] = l_sum[r] * a + w;
                    m_max[r] = nm;
                    o0[r] = fmaf(vv.x[0], w, o0[r] * a);
                    o1[r] = fmaf(vv.x[1], w, o1[r] * a);
                    o2[r] = fmaf(vv.x[2], w, o2[r] * a);
                    o3[r] = fmaf(vv.x[3], w, o3[r] * a);
                }
            }
        }
    }

    if (valid_q) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float* op = split_ws + ((size_t)(q_idx * MG_QH + qh0 + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
            *reinterpret_cast<float4*>(op + ln * 4) = make_float4(o0[r], o1[r], o2[r], o3[r]);
            if (ln == 0) { op[MG_HD] = m_max[r]; op[MG_HD + 1] = l_sum[r]; }
        }
    }
}

// Merge SPLITS + inverse orthogonal rotation R^T(o) ONCE per (m, qh) + sigmoid(gate)!!
template <int SPLITS, int SK>
__global__ void mg_attn_merge_gate_photon_sk_kernel(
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
    PhVec128 o{};
    float gl = 0.0f;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls <= 0.0f) continue;
        float w = __expf(base[s * MG_ATTN_STRIDE + MG_HD] - gm);
        gl += ls * w;
        float4 ov = *reinterpret_cast<const float4*>(base + s * MG_ATTN_STRIDE + lane * 4);
        o.x[0] = fmaf(ov.x, w, o.x[0]);
        o.x[1] = fmaf(ov.y, w, o.x[1]);
        o.x[2] = fmaf(ov.z, w, o.x[2]);
        o.x[3] = fmaf(ov.w, w, o.x[3]);
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o.x[i] *= inv;
    // EXACT inverse transform R^T(o) = D * H_128(o) ONCE per (m, qh)!
    o.rotate(true);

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
        o.x[0] * (1.0f / (1.0f + __expf(-gv.x))),
        o.x[1] * (1.0f / (1.0f + __expf(-gv.y))),
        o.x[2] * (1.0f / (1.0f + __expf(-gv.z))),
        o.x[3] * (1.0f / (1.0f + __expf(-gv.w))));
}

// Single-launch commit of ONLY the winning tree path into SWA rings & PHOTON-gamma Global KV!
// Launch: grid(MG_LAYERS, path_len), block(64) (warp 0=kh0, warp 1=kh1 for global layers!)
__global__ void mg_commit_tree_kv_photon_kernel(
    const MgPhotonKvTable* __restrict__ tbl,
    const int*             __restrict__ path_nodes,
    int path_len,
    int pos0)
{
    const int l = blockIdx.x, d = blockIdx.y, tid = threadIdx.x;
    if (d >= path_len) return;
    const int node = path_nodes[d];
    const int dst_pos = pos0 + d;
    if ((l & 3) == 3) {
        const int kh = tid >> 5;   // 0 or 1
        const int ln = tid & 31;
        const MgPhotonLayer& pl = tbl->ph[l];
        size_t s_off = ((size_t)node * MG_KVH + kh) * MG_HD;
        PhVec128 kv, vv;
        kv.load_bf16(tbl->tree_gk[l] + s_off);
        vv.load_bf16(tbl->tree_gv[l] + s_off);
        size_t tok = (size_t)kh * pl.max_ctx + dst_pos;
        kv.encode_tq4(pl.k4 + tok * PH_K_BYTES, pl.ks + tok);
        vv.encode_tq3(pl.v3 + tok * PH_V_BYTES, pl.vs + tok);
        int eslot = ph_edge_slot(dst_pos);
        kv.store_bf16(pl.ek + ((size_t)kh * PH_CAP + eslot) * MG_HD);
        vv.store_bf16(pl.ev + ((size_t)kh * PH_CAP + eslot) * MG_HD);
        if (kh == 0 && ln == 0) pl.ep[eslot] = dst_pos;
    } else {
        int slot = dst_pos & MG_SWA_MASK;
        size_t s_off = (size_t)node * MG_KVDIM + tid * 4;
        size_t d_off = (size_t)slot * MG_KVDIM + tid * 4;
        *reinterpret_cast<uint2*>(tbl->swa_k[l] + d_off) = *reinterpret_cast<const uint2*>(tbl->tree_sk[l] + s_off);
        *reinterpret_cast<uint2*>(tbl->swa_v[l] + d_off) = *reinterpret_cast<const uint2*>(tbl->tree_sv[l] + s_off);
    }
}

// Update block means for ALL 13 global layers after tree commit in ONE launch!
// Launch: grid(13, max_blk_span, MG_KVH), block(32)
__global__ void mg_photon_update_blk_mean_all_kernel(
    const MgPhotonKvTable* __restrict__ tbl,
    const int*             __restrict__ pos0_dev,
    int count)
{
    const int l = 3 + blockIdx.x * 4;
    const int b_rel = blockIdx.y;
    const int kh = blockIdx.z;
    const int ln = threadIdx.x;
    const MgPhotonLayer& pl = tbl->ph[l];
    const int pos0 = *pos0_dev;
    const int end = pos0 + count;
    const int b = (pos0 / PH_BLK) + b_rel;
    if (b * PH_BLK >= end || b >= pl.n_blk_max) return;
    int p_lo = b * PH_BLK, p_hi = min(end, p_lo + PH_BLK);
    int n = p_hi - p_lo;
    if (n <= 0) return;

    PhVec128 acc{}, x;
    size_t head_base = (size_t)kh * pl.max_ctx;
    for (int p = p_lo; p < p_hi; ++p) {
        size_t tok = head_base + p;
        x.decode_tq4(pl.k4 + tok * PH_K_BYTES, pl.ks[tok]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc.x[i] += x.x[i];
    }
    float inv_n = 1.0f / (float)n;
    float am = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { acc.x[i] *= inv_n; am = fmaxf(am, fabsf(acc.x[i])); }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
    float sc = fmaxf(am * (1.0f / 127.0f), 1e-6f);
    float isc = 1.0f / sc;
    size_t j = (size_t)kh * pl.n_blk_max + b;
    if (ln == 0) pl.kblks[j] = __float2half(sc);
    int8_t* dst = pl.kblk + j * MG_HD + ln * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = (int8_t)max(-127, min(127, __float2int_rn(acc.x[i] * isc)));
}

// ============================================================================
// PHOTON-gamma v3 Fast Kernels (100% same math, RTX 5090 sm_120a saturated!)
// ============================================================================

// Fast smem-cached int8 dp4a block scoring: 1 warp per block, 168 CTAs = 1 full wave!
// Exact same objective as mg_photon_score_blocks_kernel (max over sampled Q rows).
// Launch: grid(MG_KVH, 84), block(256) (8 warps/CTA)
__launch_bounds__(256)
__global__ void mg_photon_score_blocks_v2_kernel(
    MgPhotonLayer pl,
    const int8_t* __restrict__ qi8,
    const float*  __restrict__ qsc,
    const int*    __restrict__ pos0_dev,
    float*        __restrict__ scores_out,
    int M,
    int top_blk,
    int min_sparse_blk)
{
    const int kh = blockIdx.x;
    const int end = *pos0_dev + M;
    const int n_blocks = (end + PH_BLK - 1) / PH_BLK;
    if (top_blk <= 0 || n_blocks <= min_sparse_blk || n_blocks <= PH_SINK_BLK + PH_RECENT_BLK + top_blk) return;

    const int lo = PH_SINK_BLK;
    const int hi = n_blocks - PH_RECENT_BLK;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int ln  = tid & 31;
    const int q_base_h = kh * 16;
    const int q_stride = (M <= 16) ? 1 : ((M <= 32) ? 2 : 4);
    const int n_ms = (M + q_stride - 1) / q_stride;
    const int n_q  = n_ms * 16; // M=48 -> 12*16 = 192 -> 24 KB smem!

    __shared__ int32_t s_q[256][33]; // +1 padding -> ZERO 32-way smem bank conflicts!
    __shared__ float   s_qsc[256];
    const int32_t* q32 = reinterpret_cast<const int32_t*>(qi8);

    for (int qi = wid; qi < n_q; qi += 8) {
        int mi = (qi >> 4) * q_stride;
        int r  = qi & 15;
        int qh = q_base_h + r;
        s_q[qi][ln] = q32[(size_t)(mi * MG_QH + qh) * 32 + ln];
        if (ln == 0) s_qsc[qi] = qsc[mi * MG_QH + qh];
    }
    __syncthreads();

    const int n_warps = gridDim.y * 8;
    const int w_global = blockIdx.y * 8 + wid;
    for (int b = lo + w_global; b < hi; b += n_warps) {
        size_t j = (size_t)kh * pl.n_blk_max + b;
        const int32_t* k32 = reinterpret_cast<const int32_t*>(pl.kblk + j * MG_HD);
        // Load kblk[b] once into registers (coalesced across warp, zero repeated global/L1 loads!)
        int32_t kv[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) kv[i] = __ldg(k32 + i);
        float best = -1e30f;
        for (int qi = ln; qi < n_q; qi += 32) {
            int acc = 0;
            const int32_t* qp = s_q[qi];
            #pragma unroll
            for (int i = 0; i < 32; ++i) acc = __dp4a(qp[i], kv[i], acc);
            float val = (float)acc * s_qsc[qi];
            if (val > best) best = val;
        }
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) best = fmaxf(best, __shfl_xor_sync(0xffffffffu, best, s));
        if (ln == 0) scores_out[j] = best * __half2float(__ldg(pl.kblks + j));
    }
}

__device__ __forceinline__ void ph_mma_bf16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t ph_pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

// BF16 Tensor-Core PHOTON-gamma Global Tree Attention (mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32)
// - 1 warp = 1 Q-token x ALL 16 GQA Q-heads (ZERO cross-lane QK dot reduction!)
// - 1 CTA  = 16 warps (512 threads) = 16 Q-tokens x 16 Q-heads = 256 query rows sharing 32 KV tokens!
// - Unit-scale BF16 LUT decode for TQ4-K / TQ3-V (0 float multiplies during tile decode!)
// - Grid: dim3(SPLITS, MG_KVH, (M + 15) >> 4)  (M=48, SPLITS=28 -> 168 CTAs = 1 full wave on RTX 5090!)
template <int SPLITS>
__launch_bounds__(512, 1)
__global__ void mg_attn_photon_tc_split_tree_m16_kernel(
    const __nv_bfloat16* __restrict__ qrot_bf16, // [M, 32, 128]
    MgPhotonLayer        pl,
    const __nv_bfloat16* __restrict__ tree_gk,   // [M, 2, 128] (rotated)
    const __nv_bfloat16* __restrict__ tree_gv,   // [M, 2, 128] (rotated)
    const int*           __restrict__ pos0_dev,
    const int*           __restrict__ tree_depth,
    const uint64_t*      __restrict__ tree_mask,
    const int*           __restrict__ sel_ids,   // [2, PH_MAX_SEL_BLK]
    float*               __restrict__ split_ws,  // [M, 32, SPLITS, 132]
    int                  M,
    int                  top_blk,
    int                  min_sparse_blk)
{
    const int split_id = blockIdx.x;
    const int kh       = blockIdx.y;
    const int m_tile   = blockIdx.z;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int q_idx    = m_tile * 16 + warp;
    const bool valid_q = (q_idx < M);
    const int qh_base  = kh * 16;

    const int pos0     = *pos0_dev;
    const int n_blocks = (pos0 + PH_BLK - 1) / PH_BLK;
    const bool sparse  = (top_blk > 0) && (n_blocks > min_sparse_blk) && (n_blocks > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
    const int nb       = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : n_blocks;
    const int* my_ids  = sel_ids + (size_t)kh * PH_MAX_SEL_BLK;
    const bool do_tree = (split_id == SPLITS - 1);

    const int n_pairs = (nb + 1) >> 1;
    if (split_id >= n_pairs && !do_tree) {
        if (valid_q && t == 0) {
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[MG_HD] = -1e30f; op0[MG_HD + 1] = 0.0f;
            op1[MG_HD] = -1e30f; op1[MG_HD + 1] = 0.0f;
        }
        return;
    }

    __shared__ uint16_t s_k[32][MG_HD + 8];  // stride 68 uint32_t -> 0 bank conflicts!
    __shared__ uint16_t s_vt[MG_HD][34];     // stride 17 uint32_t -> 4x lower bank conflicts!
    __shared__ float    s_ks[32];
    __shared__ float    s_vs[32];
    __shared__ int      s_ep[PH_CAP];
    __shared__ uint16_t s_tq4[16];
    __shared__ uint16_t s_tq3[8];
    __shared__ uint8_t  s_ok[32];

    if (tid < PH_CAP) s_ep[tid] = pl.ep[tid];
    if (tid < 16) {
        static constexpr float c4[8] = {0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6180f, 2.0690f, 2.7326f};
        float v = (tid & 8) ? c4[tid & 7] : -c4[tid & 7];
        __nv_bfloat16 bv = __float2bfloat16_rn(v);
        s_tq4[tid] = *reinterpret_cast<uint16_t*>(&bv);
    }
    if (tid < 8) {
        static constexpr float c3[4] = {0.2450942f, 0.7560053f, 1.3439093f, 2.1519927f};
        float v = (tid & 4) ? c3[tid & 3] : -c3[tid & 3];
        __nv_bfloat16 bv = __float2bfloat16_rn(v);
        s_tq3[tid] = *reinterpret_cast<uint16_t*>(&bv);
    }
    __syncthreads();

    const __nv_bfloat16* qb = valid_q ? (qrot_bf16 + (size_t)(q_idx * MG_QH + qh_base) * MG_HD) : nullptr;
    const uint64_t mask_m = valid_q ? tree_mask[q_idx] : 0ULL;
    const size_t head_base = (size_t)kh * pl.max_ctx;
    const size_t edge_base = (size_t)kh * PH_CAP;

    float oa[16][4] = {};
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    auto process_tile = [&](uint32_t valid_bits) {
        if (!valid_q || valid_bits == 0u) return;
        float sc[4][4] = {};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            const uint32_t* r0 = reinterpret_cast<const uint32_t*>(qb + (g + 0) * MG_HD + k0);
            const uint32_t* r1 = reinterpret_cast<const uint32_t*>(qb + (g + 8) * MG_HD + k0);
            uint32_t qa_k[4] = { __ldg(r0 + 0), __ldg(r1 + 0), __ldg(r0 + 4), __ldg(r1 + 4) };
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int key = ni * 8 + g;
                uint32_t b[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_k[key][k0]),
                    *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 8]),
                };
                ph_mma_bf16_m16n8k16(sc[ni], qa_k, b);
            }
        }

        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
            bool v0 = ((valid_bits >> kc0) & 1u) != 0u;
            bool v1 = ((valid_bits >> kc1) & 1u) != 0u;
            float ks0 = s_ks[kc0] * MG_ATTN_SCALE;
            float ks1 = s_ks[kc1] * MG_ATTN_SCALE;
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
            bool v0 = ((valid_bits >> kc0) & 1u) != 0u;
            bool v1 = ((valid_bits >> kc1) & 1u) != 0u;
            float w00 = v0 ? __expf(sc[ni][0] - rmax0) : 0.0f;
            float w01 = v1 ? __expf(sc[ni][1] - rmax0) : 0.0f;
            float w10 = v0 ? __expf(sc[ni][2] - rmax1) : 0.0f;
            float w11 = v1 ? __expf(sc[ni][3] - rmax1) : 0.0f;
            sum0 += w00 + w01;
            sum1 += w10 + w11;
            float vs0 = v0 ? s_vs[kc0] : 0.0f;
            float vs1 = v1 ? s_vs[kc1] : 0.0f;
            w00 *= vs0; w01 *= vs1; w10 *= vs0; w11 *= vs1;
            int kt = ni >> 1, hi_k = (ni & 1) << 1;
            pa[kt][hi_k + 0] = ph_pack_bf16x2(w00, w01);
            pa[kt][hi_k + 1] = ph_pack_bf16x2(w10, w11);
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
                *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2 + 8]),
            };
            uint32_t b1[2] = {
                *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2]),
                *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2 + 8]),
            };
            ph_mma_bf16_m16n8k16(oa[ni], pa[0], b0);
            ph_mma_bf16_m16n8k16(oa[ni], pa[1], b1);
        }
    };

    for (int pi = split_id; pi < n_pairs; pi += SPLITS) {
        int bi0 = pi * 2;
        int bi1 = bi0 + 1;
        int b0 = sparse ? my_ids[bi0] : bi0;
        int b1 = (bi1 < nb) ? (sparse ? my_ids[bi1] : bi1) : -1;

        const int d0 = lane * 4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int sub = warp + h * 16;
            int b = (h == 0) ? b0 : b1;
            int p = (b >= 0) ? (b * PH_BLK + warp) : -1;
            bool ok = (p >= 0 && p < pos0);
            if (lane == 0) s_ok[sub] = ok ? 1 : 0;
            if (ok) {
                bool edge = (p < PH_ES) || ((pos0 - 1 - p) < PH_ER);
                int eslot = edge ? ph_edge_slot(p) : 0;
                if (edge && s_ep[eslot] == p) {
                    uint2 kv = *reinterpret_cast<const uint2*>(pl.ek + (edge_base + eslot) * MG_HD + d0);
                    uint2 vv = *reinterpret_cast<const uint2*>(pl.ev + (edge_base + eslot) * MG_HD + d0);
                    *reinterpret_cast<uint2*>(&s_k[sub][d0]) = kv;
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
                    s_vt[d0 + 0][sub] = vp[0];
                    s_vt[d0 + 1][sub] = vp[1];
                    s_vt[d0 + 2][sub] = vp[2];
                    s_vt[d0 + 3][sub] = vp[3];
                    if (lane == 0) { s_ks[sub] = 1.0f; s_vs[sub] = 1.0f; }
                } else {
                    size_t tok = head_base + p;
                    unsigned kw = reinterpret_cast<const uint16_t*>(pl.k4 + tok * PH_K_BYTES)[lane];
                    const uint8_t* vp = pl.v3 + tok * PH_V_BYTES;
                    unsigned lo = vp[lane];
                    unsigned hi = ((unsigned)vp[32 + (lane >> 1)] >> ((lane & 1) * 4)) & 0xFu;
                    uint16_t kb[4], vb[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        kb[i] = s_tq4[(kw >> (4 * i)) & 0xFu];
                        unsigned idx3 = (((hi >> i) & 1u) << 2) | ((lo >> (2 * i)) & 3u);
                        vb[i] = s_tq3[idx3];
                    }
                    *reinterpret_cast<uint2*>(&s_k[sub][d0]) = *reinterpret_cast<const uint2*>(kb);
                    s_vt[d0 + 0][sub] = vb[0];
                    s_vt[d0 + 1][sub] = vb[1];
                    s_vt[d0 + 2][sub] = vb[2];
                    s_vt[d0 + 3][sub] = vb[3];
                    if (lane == 0) {
                        s_ks[sub] = __half2float(pl.ks[tok]);
                        s_vs[sub] = __half2float(pl.vs[tok]);
                    }
                }
            } else {
                *reinterpret_cast<uint2*>(&s_k[sub][d0]) = make_uint2(0u, 0u);
                s_vt[d0 + 0][sub] = 0; s_vt[d0 + 1][sub] = 0; s_vt[d0 + 2][sub] = 0; s_vt[d0 + 3][sub] = 0;
                if (lane == 0) { s_ks[sub] = 0.0f; s_vs[sub] = 0.0f; }
            }
        }
        __syncthreads();
        uint32_t vb = __ballot_sync(0xffffffffu, s_ok[lane] != 0);
        process_tile(vb);
        __syncthreads();
    }

    if (do_tree) {
        for (int t0 = 0; t0 < M; t0 += 32) {
            int cnt = min(32, M - t0);
            int d0 = lane * 4;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int sub = warp + h * 16;
                if (sub < cnt) {
                    size_t off = ((size_t)(t0 + sub) * MG_KVH + kh) * MG_HD + d0;
                    uint2 kv = *reinterpret_cast<const uint2*>(tree_gk + off);
                    uint2 vv = *reinterpret_cast<const uint2*>(tree_gv + off);
                    *reinterpret_cast<uint2*>(&s_k[sub][d0]) = kv;
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
                    s_vt[d0 + 0][sub] = vp[0];
                    s_vt[d0 + 1][sub] = vp[1];
                    s_vt[d0 + 2][sub] = vp[2];
                    s_vt[d0 + 3][sub] = vp[3];
                    if (lane == 0) { s_ks[sub] = 1.0f; s_vs[sub] = 1.0f; }
                } else {
                    *reinterpret_cast<uint2*>(&s_k[sub][d0]) = make_uint2(0u, 0u);
                    s_vt[d0 + 0][sub] = 0; s_vt[d0 + 1][sub] = 0; s_vt[d0 + 2][sub] = 0; s_vt[d0 + 3][sub] = 0;
                    if (lane == 0) { s_ks[sub] = 0.0f; s_vs[sub] = 0.0f; }
                }
            }
            __syncthreads();
            uint32_t vb = (uint32_t)((mask_m >> t0) & 0xFFFFFFFFULL);
            if (cnt < 32) vb &= ((1u << cnt) - 1u);
            process_tile(vb);
            __syncthreads();
        }
    }

    if (valid_q) {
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
