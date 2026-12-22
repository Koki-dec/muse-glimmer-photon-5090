#pragma once
#include "nvfp4_kernels.cuh"
#include "photon_mg_kv.cuh"
#include "tc_attn.cuh"
#include <cublasLt.h>

// ============================================================================
// Ultra-Fast Prefill Kernels for Muse Glimmer 1.5 (RTX 5090 sm_120a)
// - cuBLASLt NVFP4 (VEC16_UE4M3, 128x4 swizzled SF, BF16 out) at M=2048/1024/512
//   -> 1,246–1,343 TFLOP/s (3.4x faster GEMMs vs custom 1D M=512; bit-exact 0.0000000!)
// - One-shot selected-block TQ4/TQ3 -> L2-hot BF16 dequant (0.09 ms / 13L!)
//   with pre-applied ks*MG_ATTN_SCALE / vs and unmasked history TC loop!
// - Bank-conflict-free SWA prefill attention (s_k[32][136], s_vt[128][34])!
// - Preserves legacy M=512 kernels for standalone unit/parity tests.
// ============================================================================

static constexpr int PF_CHUNK      = 512;
static constexpr int PF_TB         = PF_CHUNK >> 3; // 64
static constexpr int PF_MAX_CHUNK  = 2688; // 21*128; 168*2 = 336 CTAs = 1.98 waves on RTX 5090 (170 SMs, 98.8% SM!)
static constexpr int PF_TAPS_CAP   = 2048; // == DF_MG_RING_CAP
static constexpr int PF_SUB_CHUNK  = 512;
static constexpr int PF_PH_TOP_MAX = 16384; // 16384 blocks = 262,144 tokens read without block selection
static constexpr int PF_PH_MAX_BLK = PH_SINK_BLK + PF_PH_TOP_MAX + PH_RECENT_BLK + 172; // tail room is safe for misaligned pos0 + M=2688
static constexpr int PF_PH_MAX_OK  = PF_PH_MAX_BLK * PH_BLK;
static constexpr int PF_SWA_MAX_OK = 4864; // 2047 + 2688 = 4735 <= 4864!

// Legacy M=512 GEMM kept for reference parity checks
template <bool USE_QKV_S2>
__launch_bounds__(256)
__global__ void nvfp4_prefill512_gemm_kernel(
    const uint4* __restrict__ w_q, const uint32_t* __restrict__ w_s,
    const uint2* __restrict__ x_q, const uint32_t* __restrict__ x_s,
    const float* __restrict__ row_scales, float weight_scale_2, float4 qkvg_scales,
    float* __restrict__ out, int N_out, int K)
{
    constexpr int KC = 2;
    const int n_tiles = N_out >> 4, K64 = K >> 6;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3, s_lane = g + (t & 1) * 8;
    const int nt_loc = warp & 1, mq = warp >> 1;
    const int tile_base = blockIdx.x * 2, my_tile = tile_base + nt_loc;
    const bool active = (my_tile < n_tiles);

    __shared__ uint4    s_wq[2][KC][32];
    __shared__ uint32_t s_ws[2][KC][16];
    __shared__ uint2    s_xq[PF_TB][KC][32];
    __shared__ uint32_t s_xs[PF_TB][KC][8];

    float acc[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    const int tb_base = mq * 16;

    for (int k0 = 0; k0 < K64; k0 += KC) {
        if (tid < 128) {
            int ln = tid & 31, rem = tid >> 5, kc = rem & 1, nt = rem >> 1, t_id = tile_base + nt;
            if (t_id < n_tiles) {
                s_wq[nt][kc][ln] = __ldcs(w_q + ((size_t)t_id * K64 + k0 + kc) * 32 + ln);
                if (ln < 16) s_ws[nt][kc][ln] = __ldcs(w_s + ((size_t)t_id * K64 + k0 + kc) * 16 + ln);
            } else {
                s_wq[nt][kc][ln] = make_uint4(0u, 0u, 0u, 0u);
                if (ln < 16) s_ws[nt][kc][ln] = 0u;
            }
        }
        #pragma unroll
        for (int idx = tid; idx < PF_TB * KC * 32; idx += 256) {
            int ln = idx & 31, tmp = idx >> 5, kc = tmp & 1, tb = tmp >> 1;
            s_xq[tb][kc][ln] = __ldg(x_q + ((size_t)tb * K64 + k0 + kc) * 32 + ln);
        }
        #pragma unroll
        for (int idx = tid; idx < PF_TB * KC * 8; idx += 256) {
            int ln = idx & 7, tmp = idx >> 3, kc = tmp & 1, tb = tmp >> 1;
            s_xs[tb][kc][ln] = __ldg(x_s + ((size_t)tb * K64 + k0 + kc) * 8 + ln);
        }
        __syncthreads();
        if (active) {
            #pragma unroll
            for (int kc = 0; kc < KC; ++kc) {
                uint4 av = s_wq[nt_loc][kc][lane];
                uint32_t sfa = s_ws[nt_loc][kc][s_lane];
                uint32_t aa[4] = {av.x, av.y, av.z, av.w};
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int tb = tb_base + i;
                    uint2 bv = s_xq[tb][kc][lane];
                    uint32_t bb[2] = {bv.x, bv.y};
                    mma_nvfp4_m16n8k64(acc[i], aa, bb, sfa, s_xs[tb][kc][g]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    int r0 = my_tile * 16 + g, r1 = r0 + 8;
    float s2_0 = weight_scale_2, s2_1 = weight_scale_2;
    if constexpr (USE_QKV_S2) {
        s2_0 = (r0 < 4096) ? qkvg_scales.x : ((r0 < 4352) ? qkvg_scales.y : ((r0 < 4608) ? qkvg_scales.z : qkvg_scales.w));
        s2_1 = (r1 < 4096) ? qkvg_scales.x : ((r1 < 4352) ? qkvg_scales.y : ((r1 < 4608) ? qkvg_scales.z : qkvg_scales.w));
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int tb = tb_base + i, c0 = tb * 8 + t * 2, c1 = c0 + 1;
        out[(size_t)c0 * N_out + r0] = acc[i][0] * (row_scales[c0] * s2_0);
        out[(size_t)c1 * N_out + r0] = acc[i][1] * (row_scales[c1] * s2_0);
        out[(size_t)c0 * N_out + r1] = acc[i][2] * (row_scales[c0] * s2_1);
        out[(size_t)c1 * N_out + r1] = acc[i][3] * (row_scales[c1] * s2_1);
    }
}

// ============================================================================
// cuBLASLt NVFP4 packing & fused activation quantizers (128x4 swizzled UE4M3)
// ============================================================================
__global__ void pf_unpack_wq_to_lt_kernel(
    const uint4* __restrict__ w_q, const uint32_t* __restrict__ w_s,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_s, int N, int K)
{
    int tile = blockIdx.y, kk = blockIdx.x, lane = threadIdx.x;
    int g = lane >> 2, t = lane & 3, K64 = K >> 6, rq = K >> 1;
    uint4 v = __ldcs(w_q + ((size_t)tile * K64 + kk) * 32 + lane);
    int r0 = tile * 16 + g, r1 = r0 + 8;
    *reinterpret_cast<uint32_t*>(dst_q + (size_t)r0 * rq + kk * 32 + t * 4) = v.x;
    *reinterpret_cast<uint32_t*>(dst_q + (size_t)r1 * rq + kk * 32 + t * 4) = v.y;
    *reinterpret_cast<uint32_t*>(dst_q + (size_t)r0 * rq + kk * 32 + 16 + t * 4) = v.z;
    *reinterpret_cast<uint32_t*>(dst_q + (size_t)r1 * rq + kk * 32 + 16 + t * 4) = v.w;
    if (lane < 16) {
        int r = tile * 16 + lane, rb = r >> 7, r_in = r & 127;
        size_t soff = ((size_t)rb * K64 + kk) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4;
        *reinterpret_cast<uint32_t*>(dst_s + soff) = __ldcs(w_s + ((size_t)tile * K64 + kk) * 16 + lane);
    }
}

__device__ __forceinline__ void pf_store_lt_act_16(
    float4 fv, int row, int k16, int sub4, int K,
    uint8_t* __restrict__ lt_b, uint8_t* __restrict__ lt_bs)
{
    float lm = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2));
    uint8_t sb = f32_to_ue4m3(lm * (1.0f / 6.0f));
    float sv = ue4m3_to_f32_dev(sb);
    float inv_s = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
    uint16_t p16 = (uint16_t)f32x2_to_e2m1x2(fv.x * inv_s, fv.y * inv_s)
                 | ((uint16_t)f32x2_to_e2m1x2(fv.z * inv_s, fv.w * inv_s) << 8);
    uint32_t hi16 = __shfl_down_sync(0xffffffffu, (uint32_t)p16, 1);
    if ((sub4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(lt_b + (size_t)row * (K >> 1) + k16 * 8 + (sub4 << 1)) =
            (uint32_t)p16 | (hi16 << 16);
    }
    if (sub4 == 0) {
        int rb = row >> 7, r_in = row & 127, K64 = K >> 6;
        size_t soff = ((size_t)rb * K64 + (k16 >> 2)) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4 + (k16 & 3);
        lt_bs[soff] = sb;
    }
}

__launch_bounds__(512)
__global__ void pf_rmsnorm_quant_lt_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    uint8_t* __restrict__ lt_b, uint8_t* __restrict__ lt_bs, float* __restrict__ row_scales,
    int M, int D, float eps)
{
    constexpr int THREADS = 512, NW = 16, ITERS = 4;
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    __shared__ float sm_sq[NW], sm_mx[NW], s_inv_gs;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * D);
    float4 sv[ITERS]; float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) { float4 v = x4[i]; sv[j] = v; sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w; }
    }
    sq = warp_sum_f32(sq);
    if ((tid & 31) == 0) sm_sq[tid >> 5] = sq;
    __syncthreads();
    float tot = ((tid & 31) < NW) ? sm_sq[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    float rstd = rsqrtf(__shfl_sync(0xffffffffu, tot, 0) / (float)D + eps);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd * (1.0f + __bfloat162float(__ldg(w + k + 0))),
                sv[j].y * rstd * (1.0f + __bfloat162float(__ldg(w + k + 1))),
                sv[j].z * rstd * (1.0f + __bfloat162float(__ldg(w + k + 2))),
                sv[j].w * rstd * (1.0f + __bfloat162float(__ldg(w + k + 3))));
            sv[j] = nv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) sm_mx[tid >> 5] = amax;
    __syncthreads();
    float mt = ((tid & 31) < NW) ? sm_mx[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
    mt = __shfl_sync(0xffffffffu, mt, 0);
    if (tid == 0) {
        float gs = (mt > 0.0f) ? (mt / (6.0f * 448.0f)) : 1.0f;
        s_inv_gs = 1.0f / gs;
        row_scales[row] = (mt > 0.0f) ? gs : 0.0f;
    }
    __syncthreads();
    float inv_gs = s_inv_gs;
    int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 fv = make_float4(sv[j].x * inv_gs, sv[j].y * inv_gs, sv[j].z * inv_gs, sv[j].w * inv_gs);
            pf_store_lt_act_16(fv, row, i >> 2, sub4, D, lt_b, lt_bs);
        }
    }
}

__launch_bounds__(512)
__global__ void pf_quant_act_lt_kernel(
    const float* __restrict__ x, uint8_t* __restrict__ lt_b, uint8_t* __restrict__ lt_bs,
    float* __restrict__ row_scales, int M, int D)
{
    constexpr int THREADS = 512, NW = 16, ITERS = 2; // D=4096 -> D4=1024 exact!
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    __shared__ float sm_mx[NW], s_inv_gs;
    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * D);
    float4 sv[ITERS]; float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        float4 v = x4[i]; sv[j] = v;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) sm_mx[tid >> 5] = amax;
    __syncthreads();
    float mt = ((tid & 31) < NW) ? sm_mx[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
    mt = __shfl_sync(0xffffffffu, mt, 0);
    if (tid == 0) {
        float gs = (mt > 0.0f) ? (mt / (6.0f * 448.0f)) : 1.0f;
        s_inv_gs = 1.0f / gs;
        row_scales[row] = (mt > 0.0f) ? gs : 0.0f;
    }
    __syncthreads();
    float inv_gs = s_inv_gs;
    int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 fv = make_float4(sv[j].x * inv_gs, sv[j].y * inv_gs, sv[j].z * inv_gs, sv[j].w * inv_gs);
            pf_store_lt_act_16(fv, row, i >> 2, sub4, D, lt_b, lt_bs);
        }
    }
}

template <bool STATIC_SCALE>
__launch_bounds__(1024)
__global__ void pf_post_norm_add_prenorm_quant_bf16_lt_kernel(
    const __nv_bfloat16* __restrict__ mat_bf16,
    const float*         __restrict__ in_rs,
    float                w_s2,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w,
    float*               __restrict__ residual,
    uint8_t*             __restrict__ lt_b,
    uint8_t*             __restrict__ lt_bs,
    float*               __restrict__ out_rs,
    float                static_scale,
    int M, int D, float post_eps, float pre_eps,
    const float* __restrict__ abl_b, float abl_s, float abl_inv_norm)
{
    constexpr int THREADS = 1024, NW = 32, ITERS = 2; // D=6656 -> D4=1664 (1024 + 640 warp-uniform!)
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    const float msc = in_rs[row] * w_s2;
    const uint2* p4 = reinterpret_cast<const uint2*>(mat_bf16 + (size_t)row * D);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);
    __shared__ float sm_sq1[NW], sm_dot[NW], sm_sq2[NW], sm_mx[NW], s_inv_gs;

    auto bsum = [&](float v, float* sm) {
        v = warp_sum_f32(v);
        int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) sm[wp] = v;
        __syncthreads();
        float tot = sm[ln];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        return __shfl_sync(0xffffffffu, tot, 0);
    };

    float4 sv[ITERS], bv[ITERS]; uint2 pv_pk[ITERS];
    float sq1 = 0.0f, dot_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            uint2 pk = p4[i];
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
            float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
            float4 s = make_float4(f0.x * msc, f0.y * msc, f1.x * msc, f1.y * msc);
            sv[j] = s;
            sq1 += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
            if (abl_b) {
                float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
                if (abl_inv_norm > 0.0f) {
                    uint2 rpw = __ldg(reinterpret_cast<const uint2*>(post_w) + i);
                    pv_pk[j] = rpw;
                    const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&rpw);
                    b = make_float4(b.x*(1.0f+__bfloat162float(pw4[0])), b.y*(1.0f+__bfloat162float(pw4[1])),
                                    b.z*(1.0f+__bfloat162float(pw4[2])), b.w*(1.0f+__bfloat162float(pw4[3])));
                }
                bv[j] = b;
                dot_b += s.x*b.x + s.y*b.y + s.z*b.z + s.w*b.w;
            }
        }
    }
    float rstd1, coef = 0.0f;
    if (abl_b) {
        float sq_w = warp_sum_f32(sq1), dt_w = warp_sum_f32(dot_b);
        int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) { sm_sq1[wp] = sq_w; sm_dot[wp] = dt_w; }
        __syncthreads();
        float sq_t = sm_sq1[ln], dt_t = sm_dot[ln];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq_t += __shfl_xor_sync(0xffffffffu, sq_t, off);
            dt_t += __shfl_xor_sync(0xffffffffu, dt_t, off);
        }
        sq_t = __shfl_sync(0xffffffffu, sq_t, 0); dt_t = __shfl_sync(0xffffffffu, dt_t, 0);
        float inv_n = (abl_inv_norm > 0.0f) ? abl_inv_norm : 1.0f;
        float d_unit = dt_t * inv_n;
        coef = dt_t * (inv_n * inv_n * abl_s);
        rstd1 = rsqrtf(fmaxf(0.0f, sq_t + (abl_s*abl_s - 2.0f*abl_s)*d_unit*d_unit) / (float)D + post_eps);
    } else {
        rstd1 = rsqrtf(bsum(sq1, sm_sq1) / (float)D + post_eps);
    }

    float sq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 rv = rr4[i], svj = sv[j];
            if (abl_b) {
                svj.x -= coef * bv[j].x; svj.y -= coef * bv[j].y;
                svj.z -= coef * bv[j].z; svj.w -= coef * bv[j].w;
            }
            if (abl_b && abl_inv_norm > 0.0f) {
                const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&pv_pk[j]);
                rv.x += svj.x * rstd1 * (1.0f + __bfloat162float(pw4[0]));
                rv.y += svj.y * rstd1 * (1.0f + __bfloat162float(pw4[1]));
                rv.z += svj.z * rstd1 * (1.0f + __bfloat162float(pw4[2]));
                rv.w += svj.w * rstd1 * (1.0f + __bfloat162float(pw4[3]));
            } else {
                int k = i * 4;
                rv.x += svj.x * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 0)));
                rv.y += svj.y * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
                rv.z += svj.z * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 2)));
                rv.w += svj.w * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
            }
            rr4[i] = rv; sv[j] = rv;
            sq2 += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
        }
    }
    float rstd2 = rsqrtf(bsum(sq2, sm_sq2) / (float)D + pre_eps);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 0))),
                sv[j].y * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 1))),
                sv[j].z * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 2))),
                sv[j].w * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 3))));
            sv[j] = nv;
            if constexpr (!STATIC_SCALE)
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    float inv_gs;
    if constexpr (STATIC_SCALE) {
        inv_gs = 1.0f / static_scale;
        if (tid == 0) out_rs[row] = static_scale;
    } else {
        amax = warp_max_f32(amax);
        if ((tid & 31) == 0) sm_mx[tid >> 5] = amax;
        __syncthreads();
        float mt = sm_mx[tid & 31];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
        mt = __shfl_sync(0xffffffffu, mt, 0);
        if (tid == 0) {
            float gs = (mt > 0.0f) ? (mt / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            out_rs[row] = (mt > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
        inv_gs = s_inv_gs;
    }
    int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 fv = make_float4(sv[j].x * inv_gs, sv[j].y * inv_gs, sv[j].z * inv_gs, sv[j].w * inv_gs);
            pf_store_lt_act_16(fv, row, i >> 2, sub4, D, lt_b, lt_bs);
        }
    }
}

__launch_bounds__(512)
__global__ void pf_post_norm_add_bf16_lt_kernel(
    const __nv_bfloat16* __restrict__ mat_bf16,
    const float*         __restrict__ in_rs,
    float                w_s2,
    const __nv_bfloat16* __restrict__ post_w,
    float*               __restrict__ residual,
    int M, int D, float post_eps,
    const float* __restrict__ abl_b, float abl_s, float abl_inv_norm)
{
    constexpr int THREADS = 512, NW = 16;
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    const float msc = in_rs[row] * w_s2;
    const uint2* p4 = reinterpret_cast<const uint2*>(mat_bf16 + (size_t)row * D);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);
    __shared__ float sm_sq[NW], sm_dot[NW];
    float sq = 0.0f, dt = 0.0f;
    for (int i = tid; i < D4; i += THREADS) {
        uint2 pk = p4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float4 s = make_float4(f0.x * msc, f0.y * msc, f1.x * msc, f1.y * msc);
        sq += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        if (abl_b) {
            float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
            if (abl_inv_norm > 0.0f) {
                uint2 rpw = __ldg(reinterpret_cast<const uint2*>(post_w) + i);
                const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&rpw);
                b = make_float4(b.x*(1.0f+__bfloat162float(pw4[0])), b.y*(1.0f+__bfloat162float(pw4[1])),
                                b.z*(1.0f+__bfloat162float(pw4[2])), b.w*(1.0f+__bfloat162float(pw4[3])));
            }
            dt += s.x*b.x + s.y*b.y + s.z*b.z + s.w*b.w;
        }
    }
    sq = warp_sum_f32(sq); dt = warp_sum_f32(dt);
    if ((tid & 31) == 0) { sm_sq[tid >> 5] = sq; sm_dot[tid >> 5] = dt; }
    __syncthreads();
    float sq_t = ((tid & 31) < NW) ? sm_sq[tid & 31] : 0.0f;
    float dt_t = ((tid & 31) < NW) ? sm_dot[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) {
        sq_t += __shfl_xor_sync(0xffffffffu, sq_t, off);
        dt_t += __shfl_xor_sync(0xffffffffu, dt_t, off);
    }
    sq_t = __shfl_sync(0xffffffffu, sq_t, 0); dt_t = __shfl_sync(0xffffffffu, dt_t, 0);
    float coef = 0.0f, rstd;
    if (abl_b) {
        float inv_n = (abl_inv_norm > 0.0f) ? abl_inv_norm : 1.0f;
        float d_unit = dt_t * inv_n;
        coef = dt_t * (inv_n * inv_n * abl_s);
        rstd = rsqrtf(fmaxf(0.0f, sq_t + (abl_s*abl_s - 2.0f*abl_s)*d_unit*d_unit) / (float)D + post_eps);
    } else {
        rstd = rsqrtf(sq_t / (float)D + post_eps);
    }
    for (int i = tid; i < D4; i += THREADS) {
        uint2 pk = p4[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float4 s = make_float4(f0.x * msc, f0.y * msc, f1.x * msc, f1.y * msc);
        if (abl_b) {
            float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
            if (abl_inv_norm > 0.0f) {
                uint2 rpw = __ldg(reinterpret_cast<const uint2*>(post_w) + i);
                const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&rpw);
                b = make_float4(b.x*(1.0f+__bfloat162float(pw4[0])), b.y*(1.0f+__bfloat162float(pw4[1])),
                                b.z*(1.0f+__bfloat162float(pw4[2])), b.w*(1.0f+__bfloat162float(pw4[3])));
            }
            s.x -= coef * b.x; s.y -= coef * b.y; s.z -= coef * b.z; s.w -= coef * b.w;
        }
        int k = i * 4;
        float4 rv = rr4[i];
        rv.x += s.x * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 0)));
        rv.y += s.y * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
        rv.z += s.z * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 2)));
        rv.w += s.w * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
        rr4[i] = rv;
    }
}

// Pure register-only SwiGLU + static NVFP4 quant directly into cuBLASLt 128x4 layout!
// Grid: dim3(I_dim / 512, M), Block: 128 (32 groups of 16 -> 512 elems/CTA, zero smem/sync!)
__launch_bounds__(128)
__global__ void pf_swiglu_quant_bf16_lt_kernel(
    const __nv_bfloat16* __restrict__ gu_bf16,
    const float*         __restrict__ in_rs,
    float g_s2, float u_s2, float out_static_scale,
    uint8_t* __restrict__ lt_b2, uint8_t* __restrict__ lt_bs2, float* __restrict__ out_rs2,
    int I_dim, int M)
{
    const int row = blockIdx.y, tid = threadIdx.x;
    if (row >= M) return;
    if (blockIdx.x == 0 && tid == 0) out_rs2[row] = out_static_scale;
    const int grp = blockIdx.x * 32 + (tid >> 2);
    const int sub4 = tid & 3;
    const float rc = in_rs[row], sg = rc * g_s2, su = rc * u_s2, inv_gs = 1.0f / out_static_scale;
    const size_t base = (size_t)row * (2 * I_dim) + (size_t)grp * 16 + sub4 * 4;
    uint2 gp = *reinterpret_cast<const uint2*>(gu_bf16 + base);
    uint2 up = *reinterpret_cast<const uint2*>(gu_bf16 + base + I_dim);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gp);
    const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&up);
    float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
    float2 u0 = __bfloat1622float2(ub[0]), u1 = __bfloat1622float2(ub[1]);
    auto swi = [&](float g, float u) {
        g *= sg; u *= su;
        return ((g / (1.0f + __expf(-g))) * u) * inv_gs;
    };
    float4 fv = make_float4(swi(g0.x, u0.x), swi(g0.y, u0.y), swi(g1.x, u1.x), swi(g1.y, u1.y));
    pf_store_lt_act_16(fv, row, grp, sub4, I_dim, lt_b2, lt_bs2);
}

// ============================================================================
// BF16 QKV consumers (for cuBLASLt qkvg output)
// ============================================================================
__global__ void pf_photon_init_mu_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkvg_bf16, const float* __restrict__ in_rs, float k_s2,
    const int* __restrict__ pos0_dev, MgPhotonLayer pl, int M)
{
    if (*pos0_dev != 0) return;
    const int kh = blockIdx.x, ln = threadIdx.x;
    if (kh == 0) { for (int s = ln; s < PH_CAP; s += 32) pl.ep[s] = -1; }
    if (M < 0) return;
    PhVec128 acc{};
    for (int t = 0; t < M; ++t) {
        float sc = in_rs[t] * k_s2;
        const __nv_bfloat16* rp = qkvg_bf16 + (size_t)t * MG_QKVG_DIM + MG_QDIM + kh * MG_HD + ln * 4;
        PhVec128 kv;
        #pragma unroll
        for (int i = 0; i < 4; ++i) kv.x[i] = __bfloat162float(rp[i]) * sc;
        float rstd = rsqrtf(kv.dot(kv) * (1.0f / 128.0f) + MG_RMS_EPS);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc.x[i] += kv.x[i] * rstd;
    }
    float inv_m = 1.0f / (float)M;
    #pragma unroll
    for (int i = 0; i < 4; ++i) acc.x[i] *= inv_m;
    acc.store_f32(pl.mu + kh * MG_HD);
}

__global__ void pf_qk_norm_nope_photon_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkvg_bf16, const float* __restrict__ in_rs, float4 qs2,
    const int* __restrict__ pos0_dev,
    __nv_bfloat16* __restrict__ qrot_bf16_out, int8_t* __restrict__ qi8_out, float* __restrict__ qsc_out,
    MgPhotonLayer pl, int M, int n_valid)
{
    const int t = blockIdx.x, h = blockIdx.y, ln = threadIdx.x;
    const __nv_bfloat16* row = qkvg_bf16 + (size_t)t * MG_QKVG_DIM;
    const float rt = in_rs[t];
    auto load_vec = [&](size_t base, float sc, PhVec128& out) {
        const __nv_bfloat16* p = row + base + ln * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) out.x[i] = __bfloat162float(p[i]) * sc;
    };
    if (h < 32) {
        PhVec128 q; load_vec((size_t)h * MG_HD, rt * qs2.x, q);
        float rstd = rsqrtf(q.dot(q) * (1.0f / 128.0f) + MG_RMS_EPS) * MG_QK_SCALE;
        #pragma unroll
        for (int i = 0; i < 4; ++i) q.x[i] *= rstd;
        q.rotate(false);
        size_t qoff = (size_t)(t * MG_QH + h) * MG_HD;
        q.store_bf16(qrot_bf16_out + qoff);
        float am = fmaxf(fmaxf(fabsf(q.x[0]), fabsf(q.x[1])), fmaxf(fabsf(q.x[2]), fabsf(q.x[3])));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        float sc = fmaxf(am * (1.0f / 127.0f), 1e-6f), isc = 1.0f / sc;
        int8_t* dst = qi8_out + qoff + ln * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = (int8_t)max(-127, min(127, __float2int_rn(q.x[i] * isc)));
        if (ln == 0) qsc_out[t * MG_QH + h] = sc;
        return;
    }
    int pos = *pos0_dev + t;
    // v8: pad rows never touch the exact-edge ring; only the final PH_ER real rows own a slot (no write race)
    const bool own_edge = (t < n_valid) && (pos < PH_ES || t >= n_valid - PH_ER);
    if (h < 34) {
        int kh = h - 32; PhVec128 k, mu;
        load_vec(MG_QDIM + (size_t)kh * MG_HD, rt * qs2.y, k);
        float rstd = rsqrtf(k.dot(k) * (1.0f / 128.0f) + MG_RMS_EPS);
        mu.load(pl.mu + kh * MG_HD);
        #pragma unroll
        for (int i = 0; i < 4; ++i) k.x[i] = k.x[i] * rstd - mu.x[i];
        k.rotate(false);
        size_t tok = (size_t)kh * pl.max_ctx + pos;
        k.encode_tq4(pl.k4 + tok * PH_K_BYTES, pl.ks + tok);
        if (!own_edge) return;
        int eslot = ph_edge_slot(pos);
        k.store_bf16(pl.ek + ((size_t)kh * PH_CAP + eslot) * MG_HD);
        if (kh == 0 && ln == 0) pl.ep[eslot] = pos;
        return;
    }
    int vh = h - 34; PhVec128 v;
    load_vec(MG_QDIM + MG_KVDIM + (size_t)vh * MG_HD, rt * qs2.z, v);
    v.rotate(false);
    size_t tok = (size_t)vh * pl.max_ctx + pos;
    v.encode_tq3(pl.v3 + tok * PH_V_BYTES, pl.vs + tok);
    if (!own_edge) return;
    int eslot = ph_edge_slot(pos);
    v.store_bf16(pl.ev + ((size_t)vh * PH_CAP + eslot) * MG_HD);
}

__global__ void pf_qk_norm_rope_write_swa_bf16_kernel(
    const __nv_bfloat16* __restrict__ qkvg_bf16, const float* __restrict__ in_rs, float4 qs2,
    const int* __restrict__ pos0_dev,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring, int M)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const float rt = in_rs[t];
    const __nv_bfloat16* row = qkvg_bf16 + (size_t)t * MG_QKVG_DIM;
    if (h >= 34) {
        int vh = h - 34; size_t base = MG_QDIM + MG_KVDIM + vh * MG_HD;
        float sc = rt * qs2.z;
        __nv_bfloat16* vd = v_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + vh * MG_HD;
        vd[i] = __float2bfloat16(__bfloat162float(row[base + i]) * sc);
        vd[i + 64] = __float2bfloat16(__bfloat162float(row[base + i + 64]) * sc);
        return;
    }
    __shared__ float ws[2];
    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * MG_HD) : (size_t)(MG_QDIM + (h - 32) * MG_HD);
    float sc = rt * (is_q ? qs2.x : qs2.y);
    float x0 = __bfloat162float(row[base + i]) * sc;
    float x1 = __bfloat162float(row[base + i + 64]) * sc;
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
        __nv_bfloat16* kd = k_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + (h - 32) * MG_HD;
        kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1);
    }
}

template <int SPLITS, bool ROTATE_OUT>
__global__ void pf_attn_merge_gate_bf16_kernel(
    const float* __restrict__ split_ws, const __nv_bfloat16* __restrict__ qkvg_bf16,
    const float* __restrict__ in_rs, float gate_s2, float* __restrict__ out, int M)
{
    const int m = blockIdx.x, qh = blockIdx.y, lane = threadIdx.x;
    const float* base = split_ws + ((size_t)(m * MG_QH + qh) * SPLITS) * MG_ATTN_STRIDE;
    float gm = -1e30f;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * MG_ATTN_STRIDE + MG_HD]);
    }
    PhVec128 o{}; float gl = 0.0f;
    for (int s = 0; s < SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + MG_HD + 1];
        if (ls <= 0.0f) continue;
        float w = __expf(base[s * MG_ATTN_STRIDE + MG_HD] - gm); gl += ls * w;
        float4 ov = *reinterpret_cast<const float4*>(base + s * MG_ATTN_STRIDE + lane * 4);
        o.x[0] = fmaf(ov.x, w, o.x[0]); o.x[1] = fmaf(ov.y, w, o.x[1]);
        o.x[2] = fmaf(ov.z, w, o.x[2]); o.x[3] = fmaf(ov.w, w, o.x[3]);
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) o.x[i] *= inv;
    if constexpr (ROTATE_OUT) o.rotate(true);
    const float gsc = in_rs[m] * gate_s2;
    const uint2 gpk = *reinterpret_cast<const uint2*>(qkvg_bf16 + (size_t)m * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + qh * MG_HD + lane * 4);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gpk);
    float2 g0 = __bfloat1622float2(gb[0]), g1 = __bfloat1622float2(gb[1]);
    *reinterpret_cast<float4*>(out + (size_t)m * MG_QDIM + qh * MG_HD + lane * 4) = make_float4(
        o.x[0] * (1.0f / (1.0f + __expf(-(g0.x * gsc)))),
        o.x[1] * (1.0f / (1.0f + __expf(-(g0.y * gsc)))),
        o.x[2] * (1.0f / (1.0f + __expf(-(g1.x * gsc)))),
        o.x[3] * (1.0f / (1.0f + __expf(-(g1.y * gsc)))));
}

// ============================================================================
// Block scoring / selection + one-shot L2-hot BF16 PHOTON + bank-conflict-free SWA
// ============================================================================
__launch_bounds__(256)
__global__ void mg_photon_score_blocks_prefill_kernel(
    MgPhotonLayer pl, const int8_t* __restrict__ qi8, const float* __restrict__ qsc,
    const int* __restrict__ pos0_dev, float* __restrict__ scores_out,
    int M, int top_blk, int min_sparse_blk)
{
    const int kh = blockIdx.x, b_hist_end = (*pos0_dev) / PH_BLK;
    if (top_blk <= 0 || b_hist_end <= min_sparse_blk || b_hist_end <= PH_SINK_BLK + PH_RECENT_BLK + top_blk) return;
    const int lo = PH_SINK_BLK, hi = b_hist_end - PH_RECENT_BLK;
    const int tid = threadIdx.x, wid = tid >> 5, ln = tid & 31, q_base_h = kh * 16;
    const int q_stride = max(1, (M + 15) / 16);
    const int n_ms = min(16, (M + q_stride - 1) / q_stride), n_q = n_ms * 16;
    __shared__ int32_t s_q[256][33];
    __shared__ float   s_qsc[256];
    const int32_t* q32 = reinterpret_cast<const int32_t*>(qi8);
    for (int qi = wid; qi < n_q; qi += 8) {
        int mi = min(M - 1, (qi >> 4) * q_stride), r = qi & 15, qh = q_base_h + r;
        s_q[qi][ln] = q32[(size_t)(mi * MG_QH + qh) * 32 + ln];
        if (ln == 0) s_qsc[qi] = qsc[mi * MG_QH + qh];
    }
    __syncthreads();
    const int n_warps = gridDim.y * 8, w_global = blockIdx.y * 8 + wid;
    for (int b = lo + w_global; b < hi; b += n_warps) {
        size_t j = (size_t)kh * pl.n_blk_max + b;
        const int32_t* k32 = reinterpret_cast<const int32_t*>(pl.kblk + j * MG_HD);
        int32_t kv[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) kv[i] = __ldg(k32 + i);
        float best = -1e30f;
        for (int qi = ln; qi < n_q; qi += 32) {
            int acc = 0; const int32_t* qp = s_q[qi];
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

__global__ void mg_photon_select_blocks_prefill_kernel(
    MgPhotonLayer pl, const float* __restrict__ scores, const int* __restrict__ pos0_dev,
    int* __restrict__ sel_ids, int top_blk, int min_sparse_blk)
{
    const int kh = blockIdx.x, tid = threadIdx.x, b_hist_end = (*pos0_dev) / PH_BLK;
    if (top_blk <= 0 || b_hist_end <= min_sparse_blk || b_hist_end <= PH_SINK_BLK + PH_RECENT_BLK + top_blk) return;
    int* out = sel_ids + (size_t)kh * PH_MAX_SEL_BLK;
    const float* sc = scores + (size_t)kh * pl.n_blk_max;
    const int lo = PH_SINK_BLK, hi = b_hist_end - PH_RECENT_BLK;
    for (int i = tid; i < PH_SINK_BLK; i += 256) out[i] = i;
    for (int i = tid; i < PH_RECENT_BLK; i += 256) out[PH_SINK_BLK + top_blk + i] = hi + i;
    __shared__ float s_min[256], s_max[256], s_gmin, s_inv_span;
    __shared__ int s_hist[256], s_cut_bin, s_above_cnt, s_tie_pos, s_rem;
    float lmin = 1e30f, lmax = -1e30f;
    for (int b = lo + tid; b < hi; b += 256) { float x = sc[b]; lmin = fminf(lmin, x); lmax = fmaxf(lmax, x); }
    s_min[tid] = lmin; s_max[tid] = lmax; s_hist[tid] = 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) { s_min[tid] = fminf(s_min[tid], s_min[tid + s]); s_max[tid] = fmaxf(s_max[tid], s_max[tid + s]); }
        __syncthreads();
    }
    if (tid == 0) {
        float gmin = s_min[0], gmax = s_max[0];
        s_gmin = gmin; s_inv_span = (gmax > gmin + 1e-9f) ? (255.0f / (gmax - gmin)) : 0.0f;
        s_above_cnt = 0; s_tie_pos = 0;
    }
    __syncthreads();
    if (s_inv_span == 0.0f) { for (int i = tid; i < top_blk; i += 256) out[PH_SINK_BLK + i] = lo + i; return; }
    float gmin = s_gmin, inv_sp = s_inv_span;
    for (int b = lo + tid; b < hi; b += 256) atomicAdd(&s_hist[min(255, max(0, (int)((sc[b] - gmin) * inv_sp)))], 1);
    __syncthreads();
    if (tid == 0) {
        int acc = 0, cut = 0;
        for (int bin = 255; bin >= 0; --bin) { int c = s_hist[bin]; if (acc + c >= top_blk) { cut = bin; break; } acc += c; }
        s_cut_bin = cut; s_above_cnt = 0; s_rem = top_blk - acc;
    }
    __syncthreads();
    int cut = s_cut_bin, rem = s_rem, above_base = top_blk - rem;
    for (int b = lo + tid; b < hi; b += 256) {
        int bin = min(255, max(0, (int)((sc[b] - gmin) * inv_sp)));
        if (bin > cut) out[PH_SINK_BLK + atomicAdd(&s_above_cnt, 1)] = b;
        else if (bin == cut) { int pos = atomicAdd(&s_tie_pos, 1); if (pos < rem) out[PH_SINK_BLK + above_base + pos] = b; }
    }
}

__global__ void pf_dequant_photon_sel_bf16_kernel(
    MgPhotonLayer pl, const int* __restrict__ pos0_dev, const int* __restrict__ sel_ids,
    __nv_bfloat16* __restrict__ out_k, __nv_bfloat16* __restrict__ out_v,
    int M, int top_blk, int min_sparse_blk, int max_out_keys)
{
    const int bi = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x;
    const int key_in_blk = tid >> 4, sub = tid & 15, d0 = sub * 8;
    const int pos0 = *pos0_dev, vis_end = pos0 + M;
    const int n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
    const bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
    const int nb_hist = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : b_hist_end;
    const int nb_tail = n_blocks - b_hist_end;
    if (bi >= nb_hist + nb_tail) return;
    const int b = (bi < nb_hist) ? (sparse ? sel_ids[(size_t)kh * PH_MAX_SEL_BLK + bi] : bi) : (b_hist_end + (bi - nb_hist));
    const int p = b * PH_BLK + key_in_blk, dst_key = bi * PH_BLK + key_in_blk;
    if (dst_key >= max_out_keys) return;
    __nv_bfloat16* kd = out_k + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    __nv_bfloat16* vd = out_v + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    if (p < 0 || p >= vis_end) {
        *reinterpret_cast<uint4*>(kd) = make_uint4(0,0,0,0);
        *reinterpret_cast<uint4*>(vd) = make_uint4(0,0,0,0);
        return;
    }
    static constexpr float c4[8] = {0.1284f, 0.3881f, 0.6568f, 0.9424f, 1.2562f, 1.6180f, 2.0690f, 2.7326f};
    static constexpr float c3[4] = {0.2450942f, 0.7560053f, 1.3439093f, 2.1519927f};
    bool edge = (p < PH_ES) || ((vis_end - 1 - p) < PH_ER);
    int eslot = edge ? ph_edge_slot(p) : 0;
    if (edge && pl.ep[eslot] == p) {
        size_t eoff = ((size_t)kh * PH_CAP + eslot) * MG_HD + d0;
        uint4 kv = *reinterpret_cast<const uint4*>(pl.ek + eoff);
        uint4 vv = *reinterpret_cast<const uint4*>(pl.ev + eoff);
        const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        __nv_bfloat162 ko[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(kp2[i]); ko[i] = __floats2bfloat162_rn(f.x * MG_ATTN_SCALE, f.y * MG_ATTN_SCALE); }
        *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<uint4*>(ko);
        *reinterpret_cast<uint4*>(vd) = vv;
    } else {
        size_t tok = (size_t)kh * pl.max_ctx + p;
        float ks = __half2float(pl.ks[tok]) * MG_ATTN_SCALE, vs = __half2float(pl.vs[tok]);
        uint32_t kw = reinterpret_cast<const uint32_t*>(pl.k4 + tok * PH_K_BYTES)[sub];
        const uint8_t* vp = pl.v3 + tok * PH_V_BYTES;
        uint16_t lo = *reinterpret_cast<const uint16_t*>(vp + sub * 2);
        uint8_t  hi = vp[32 + sub];
        __nv_bfloat162 ko[4], vo[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned i0 = (kw >> (8 * i)) & 0xFu, i1 = (kw >> (8 * i + 4)) & 0xFu;
            ko[i] = __floats2bfloat162_rn(((i0 & 8) ? c4[i0 & 7] : -c4[i0 & 7]) * ks,
                                          ((i1 & 8) ? c4[i1 & 7] : -c4[i1 & 7]) * ks);
            unsigned v0i = (((hi >> (2 * i)) & 1u) << 2) | ((lo >> (4 * i)) & 3u);
            unsigned v1i = (((hi >> (2 * i + 1)) & 1u) << 2) | ((lo >> (4 * i + 2)) & 3u);
            vo[i] = __floats2bfloat162_rn(((v0i & 4) ? c3[v0i & 3] : -c3[v0i & 3]) * vs,
                                          ((v1i & 4) ? c3[v1i & 3] : -c3[v1i & 3]) * vs);
        }
        *reinterpret_cast<uint4*>(kd) = *reinterpret_cast<uint4*>(ko);
        *reinterpret_cast<uint4*>(vd) = *reinterpret_cast<uint4*>(vo);
    }
}

template <int SPLITS>
__launch_bounds__(512)
__global__ void pf_attn_photon_bf16_l2_kernel(
    const __nv_bfloat16* __restrict__ qrot_bf16,
    const __nv_bfloat16* __restrict__ k_l2, const __nv_bfloat16* __restrict__ v_l2,
    const int* __restrict__ pos0_dev, float* __restrict__ split_ws,
    int M, int top_blk, int min_sparse_blk, int max_out_keys)
{
    const int split_id = blockIdx.x, kh = blockIdx.y, m_tile = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q_idx = m_tile * 16 + warp;
    const bool valid_q = (q_idx < M);
    const int qh_base = kh * 16;

    const int pos0 = *pos0_dev, vis_end = pos0 + M;
    const int n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
    const bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
    const int nb_hist = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : b_hist_end;
    const int nb_tail = n_blocks - b_hist_end;
    const int n_hist_keys = nb_hist * PH_BLK, n_all_keys = (nb_hist + nb_tail) * PH_BLK;
    const int end_keys = min(n_all_keys, n_hist_keys + ((pos0 + min(M - 1, m_tile * 16 + 15)) - b_hist_end * PH_BLK + 1));
    const int p_q_rel = valid_q ? (n_hist_keys + (pos0 + q_idx) - b_hist_end * PH_BLK) : -1;

    __shared__ uint16_t s_k[32][MG_HD + 8];
    __shared__ uint16_t s_vt[MG_HD][34];

    uint32_t qa[8][4];
    if (valid_q) {
        const __nv_bfloat16* qb = qrot_bf16 + (size_t)(q_idx * MG_QH + qh_base) * MG_HD;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            const uint32_t* r0 = reinterpret_cast<const uint32_t*>(qb + (g + 0) * MG_HD + k0);
            const uint32_t* r1 = reinterpret_cast<const uint32_t*>(qb + (g + 8) * MG_HD + k0);
            qa[ki][0] = __ldg(r0 + 0); qa[ki][1] = __ldg(r1 + 0); qa[ki][2] = __ldg(r0 + 4); qa[ki][3] = __ldg(r1 + 4);
        }
    }
    const __nv_bfloat16* kb_head = k_l2 + (size_t)kh * max_out_keys * MG_HD;
    const __nv_bfloat16* vb_head = v_l2 + (size_t)kh * max_out_keys * MG_HD;
    float oa[16][4] = {}; float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    auto step_tile = [&](int kb, int cnt, int my_cnt) {
        for (int idx = tid; idx < 32 * 16; idx += 512) {
            int kt = idx >> 4, c8 = (idx & 15) << 3;
            if (kt < cnt) {
                uint4 kv = *reinterpret_cast<const uint4*>(kb_head + (size_t)(kb + kt) * MG_HD + c8);
                uint4 vv = *reinterpret_cast<const uint4*>(vb_head + (size_t)(kb + kt) * MG_HD + c8);
                *reinterpret_cast<uint4*>(&s_k[kt][c8]) = kv;
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[c8 + c][kt] = vp[c];
            } else {
                *reinterpret_cast<uint4*>(&s_k[kt][c8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[c8 + c][kt] = 0;
            }
        }
        __syncthreads();
        if (valid_q && my_cnt > 0) {
            float sc[4][4] = {};
            #pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                int k0 = ki * 16 + t * 2;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int key = ni * 8 + g;
                    uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_k[key][k0]), *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 8]) };
                    ph_mma_bf16_m16n8k16(sc[ni], qa[ki], b);
                }
            }
            float rmax0 = m0, rmax1 = m1;
            if (my_cnt == 32) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) { rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1])); rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3])); }
            } else {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                    sc[ni][0] = (kc0 < my_cnt) ? sc[ni][0] : -1e30f; sc[ni][1] = (kc1 < my_cnt) ? sc[ni][1] : -1e30f;
                    sc[ni][2] = (kc0 < my_cnt) ? sc[ni][2] : -1e30f; sc[ni][3] = (kc1 < my_cnt) ? sc[ni][3] : -1e30f;
                    rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1])); rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
                }
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1)); rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1)); rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            float al0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - rmax0), al1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - rmax1);
            float sum0 = 0.0f, sum1 = 0.0f; uint32_t pa[2][4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                float w00 = (kc0 < my_cnt) ? __expf(sc[ni][0] - rmax0) : 0.0f, w01 = (kc1 < my_cnt) ? __expf(sc[ni][1] - rmax0) : 0.0f;
                float w10 = (kc0 < my_cnt) ? __expf(sc[ni][2] - rmax1) : 0.0f, w11 = (kc1 < my_cnt) ? __expf(sc[ni][3] - rmax1) : 0.0f;
                sum0 += w00 + w01; sum1 += w10 + w11;
                pa[ni >> 1][((ni & 1) << 1) + 0] = ph_pack_bf16x2(w00, w01);
                pa[ni >> 1][((ni & 1) << 1) + 1] = ph_pack_bf16x2(w10, w11);
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 = fmaf(l0, al0, sum0); m0 = rmax0; l1 = fmaf(l1, al1, sum1); m1 = rmax1;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                oa[ni][0] *= al0; oa[ni][1] *= al0; oa[ni][2] *= al1; oa[ni][3] *= al1;
                int dim = ni * 8 + g;
                uint32_t b0[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2]), *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2 + 8]) };
                uint32_t b1[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2]), *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2 + 8]) };
                ph_mma_bf16_m16n8k16(oa[ni], pa[0], b0);
                ph_mma_bf16_m16n8k16(oa[ni], pa[1], b1);
            }
        }
        __syncthreads();
    };

    const int n_tiles_hist = (n_hist_keys + 31) >> 5;
    for (int ti = split_id; ti < n_tiles_hist; ti += SPLITS) {
        int kb = ti * 32, cnt = min(32, n_hist_keys - kb);
        step_tile(kb, cnt, cnt);
    }
    if (split_id == SPLITS - 1) {
        for (int kb = n_hist_keys; kb < end_keys; kb += 32) {
            int cnt = min(32, end_keys - kb);
            int my_cnt = (kb <= p_q_rel) ? min(cnt, p_q_rel - kb + 1) : 0;
            step_tile(kb, cnt, my_cnt);
        }
    }
    if (valid_q) {
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0 = ni * 8 + t * 2;
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[d0] = oa[ni][0]; op0[d0 + 1] = oa[ni][1]; op1[d0] = oa[ni][2]; op1[d0 + 1] = oa[ni][3];
        }
        if (t == 0) {
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[MG_HD] = m0; op0[MG_HD + 1] = l0; op1[MG_HD] = m1; op1[MG_HD + 1] = l1;
        }
    }
}

// Fallback PHOTON prefill when top_blk > PF_PH_TOP_MAX (register-cached qa[8][4])
template <int SPLITS>
__launch_bounds__(512, 1)
__global__ void mg_attn_photon_tc_prefill_kernel(
    const __nv_bfloat16* __restrict__ qrot_bf16, MgPhotonLayer pl,
    const int* __restrict__ pos0_dev, const int* __restrict__ sel_ids, float* __restrict__ split_ws,
    int M, int top_blk, int min_sparse_blk)
{
    const int split_id = blockIdx.x, kh = blockIdx.y, m_tile = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q_idx = m_tile * 16 + warp; const bool valid_q = (q_idx < M); const int qh_base = kh * 16;
    const int pos0 = *pos0_dev, vis_end = pos0 + M;
    const int n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
    const bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
    const int nb_main = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : n_blocks;
    const int* my_ids = sel_ids + (size_t)kh * PH_MAX_SEL_BLK;
    const int p_q = valid_q ? (pos0 + q_idx) : -1;
    __shared__ uint16_t s_k[32][MG_HD + 8], s_vt[MG_HD][34], s_tq4[16], s_tq3[8];
    __shared__ float s_ks[32], s_vs[32]; __shared__ int s_pos[32], s_ep[PH_CAP];
    if (tid < PH_CAP) s_ep[tid] = pl.ep[tid];
    if (tid < 16) { static constexpr float c4[8] = {0.1284f,0.3881f,0.6568f,0.9424f,1.2562f,1.6180f,2.0690f,2.7326f}; __nv_bfloat16 bv = __float2bfloat16_rn((tid&8)?c4[tid&7]:-c4[tid&7]); s_tq4[tid] = *reinterpret_cast<uint16_t*>(&bv); }
    if (tid < 8) { static constexpr float c3[4] = {0.2450942f,0.7560053f,1.3439093f,2.1519927f}; __nv_bfloat16 bv = __float2bfloat16_rn((tid&4)?c3[tid&3]:-c3[tid&3]); s_tq3[tid] = *reinterpret_cast<uint16_t*>(&bv); }
    __syncthreads();
    uint32_t qa[8][4];
    if (valid_q) {
        const __nv_bfloat16* qb = qrot_bf16 + (size_t)(q_idx * MG_QH + qh_base) * MG_HD;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
            float2 f0 = __bfloat1622float2(__ldg(r0+0)), f1 = __bfloat1622float2(__ldg(r1+0)), f2 = __bfloat1622float2(__ldg(r0+4)), f3 = __bfloat1622float2(__ldg(r1+4));
            qa[ki][0] = ph_pack_bf16x2(f0.x*MG_ATTN_SCALE, f0.y*MG_ATTN_SCALE); qa[ki][1] = ph_pack_bf16x2(f1.x*MG_ATTN_SCALE, f1.y*MG_ATTN_SCALE);
            qa[ki][2] = ph_pack_bf16x2(f2.x*MG_ATTN_SCALE, f2.y*MG_ATTN_SCALE); qa[ki][3] = ph_pack_bf16x2(f3.x*MG_ATTN_SCALE, f3.y*MG_ATTN_SCALE);
        }
    }
    const size_t head_base = (size_t)kh * pl.max_ctx, edge_base = (size_t)kh * PH_CAP;
    float oa[16][4] = {}; float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    auto load_pair = [&](int b0, int b1) {
        int d0 = lane * 4;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int sub = warp + h * 16, b = h ? b1 : b0, p = (b >= 0) ? (b * PH_BLK + warp) : -1;
            bool ok = (p >= 0 && p < vis_end); if (lane == 0) s_pos[sub] = ok ? p : -1;
            if (ok) {
                bool edge = (p < PH_ES) || ((vis_end - 1 - p) < PH_ER);
                int eslot = edge ? ph_edge_slot(p) : 0;
                if (edge && s_ep[eslot] == p) {
                    uint2 kv = *reinterpret_cast<const uint2*>(pl.ek + (edge_base + eslot) * MG_HD + d0);
                    uint2 vv = *reinterpret_cast<const uint2*>(pl.ev + (edge_base + eslot) * MG_HD + d0);
                    *reinterpret_cast<uint2*>(&s_k[sub][d0]) = kv;
                    const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
                    s_vt[d0+0][sub]=vp[0]; s_vt[d0+1][sub]=vp[1]; s_vt[d0+2][sub]=vp[2]; s_vt[d0+3][sub]=vp[3];
                    if (lane == 0) { s_ks[sub] = 1.0f; s_vs[sub] = 1.0f; }
                } else {
                    size_t tok = head_base + p;
                    unsigned kw = reinterpret_cast<const uint16_t*>(pl.k4 + tok * PH_K_BYTES)[lane];
                    const uint8_t* vp = pl.v3 + tok * PH_V_BYTES;
                    unsigned lo = vp[lane], hi = ((unsigned)vp[32 + (lane >> 1)] >> ((lane & 1) * 4)) & 0xFu;
                    uint16_t kb[4], vb[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) { kb[i] = s_tq4[(kw >> (4*i)) & 0xFu]; vb[i] = s_tq3[(((hi >> i) & 1u) << 2) | ((lo >> (2*i)) & 3u)]; }
                    *reinterpret_cast<uint2*>(&s_k[sub][d0]) = *reinterpret_cast<const uint2*>(kb);
                    s_vt[d0+0][sub]=vb[0]; s_vt[d0+1][sub]=vb[1]; s_vt[d0+2][sub]=vb[2]; s_vt[d0+3][sub]=vb[3];
                    if (lane == 0) { s_ks[sub] = __half2float(pl.ks[tok]); s_vs[sub] = __half2float(pl.vs[tok]); }
                }
            } else {
                *reinterpret_cast<uint2*>(&s_k[sub][d0]) = make_uint2(0,0);
                s_vt[d0+0][sub]=0; s_vt[d0+1][sub]=0; s_vt[d0+2][sub]=0; s_vt[d0+3][sub]=0;
                if (lane == 0) { s_ks[sub] = 0.0f; s_vs[sub] = 0.0f; }
            }
        }
    };
    auto process_tile = [&](uint32_t vb) {
        if (!valid_q || vb == 0u) return;
        float sc[4][4] = {};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) { int key = ni*8+g; uint32_t b[2]={*reinterpret_cast<const uint32_t*>(&s_k[key][k0]),*reinterpret_cast<const uint32_t*>(&s_k[key][k0+8])}; ph_mma_bf16_m16n8k16(sc[ni],qa[ki],b); }
        }
        float rmax0=m0, rmax1=m1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int kc0=ni*8+t*2, kc1=kc0+1; bool v0=(vb>>kc0)&1u, v1=(vb>>kc1)&1u; float ks0=s_ks[kc0], ks1=s_ks[kc1];
            sc[ni][0]=v0?sc[ni][0]*ks0:-1e30f; sc[ni][1]=v1?sc[ni][1]*ks1:-1e30f; sc[ni][2]=v0?sc[ni][2]*ks0:-1e30f; sc[ni][3]=v1?sc[ni][3]*ks1:-1e30f;
            rmax0=fmaxf(rmax0,fmaxf(sc[ni][0],sc[ni][1])); rmax1=fmaxf(rmax1,fmaxf(sc[ni][2],sc[ni][3]));
        }
        rmax0=fmaxf(rmax0,__shfl_xor_sync(0xffffffffu,rmax0,1)); rmax0=fmaxf(rmax0,__shfl_xor_sync(0xffffffffu,rmax0,2));
        rmax1=fmaxf(rmax1,__shfl_xor_sync(0xffffffffu,rmax1,1)); rmax1=fmaxf(rmax1,__shfl_xor_sync(0xffffffffu,rmax1,2));
        float al0=(l0==0.0f)?0.0f:__expf(m0-rmax0), al1=(l1==0.0f)?0.0f:__expf(m1-rmax1), sum0=0.0f, sum1=0.0f; uint32_t pa[2][4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int kc0=ni*8+t*2, kc1=kc0+1; bool v0=(vb>>kc0)&1u, v1=(vb>>kc1)&1u;
            float w00=v0?__expf(sc[ni][0]-rmax0):0.0f, w01=v1?__expf(sc[ni][1]-rmax0):0.0f, w10=v0?__expf(sc[ni][2]-rmax1):0.0f, w11=v1?__expf(sc[ni][3]-rmax1):0.0f;
            sum0+=w00+w01; sum1+=w10+w11; float vs0=v0?s_vs[kc0]:0.0f, vs1=v1?s_vs[kc1]:0.0f;
            pa[ni>>1][((ni&1)<<1)+0]=ph_pack_bf16x2(w00*vs0,w01*vs1); pa[ni>>1][((ni&1)<<1)+1]=ph_pack_bf16x2(w10*vs0,w11*vs1);
        }
        sum0+=__shfl_xor_sync(0xffffffffu,sum0,1); sum0+=__shfl_xor_sync(0xffffffffu,sum0,2);
        sum1+=__shfl_xor_sync(0xffffffffu,sum1,1); sum1+=__shfl_xor_sync(0xffffffffu,sum1,2);
        l0=fmaf(l0,al0,sum0); m0=rmax0; l1=fmaf(l1,al1,sum1); m1=rmax1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            oa[ni][0]*=al0; oa[ni][1]*=al0; oa[ni][2]*=al1; oa[ni][3]*=al1; int dim=ni*8+g;
            uint32_t b0[2]={*reinterpret_cast<const uint32_t*>(&s_vt[dim][t*2]),*reinterpret_cast<const uint32_t*>(&s_vt[dim][t*2+8])};
            uint32_t b1[2]={*reinterpret_cast<const uint32_t*>(&s_vt[dim][16+t*2]),*reinterpret_cast<const uint32_t*>(&s_vt[dim][16+t*2+8])};
            ph_mma_bf16_m16n8k16(oa[ni],pa[0],b0); ph_mma_bf16_m16n8k16(oa[ni],pa[1],b1);
        }
    };
    int n_main_pairs = (nb_main + 1) >> 1;
    for (int pi = split_id; pi < n_main_pairs; pi += SPLITS) {
        int bi0=pi*2, bi1=bi0+1, b0=sparse?my_ids[bi0]:bi0, b1=(bi1<nb_main)?(sparse?my_ids[bi1]:bi1):-1;
        if (!sparse && b0*PH_BLK > pos0 + min(M-1, m_tile*16+15)) continue;
        load_pair(b0, b1); __syncthreads();
        int sp = s_pos[lane]; process_tile(__ballot_sync(0xffffffffu, sp >= 0 && sp <= p_q)); __syncthreads();
    }
    if (sparse && split_id == SPLITS - 1) {
        int n_tail_pairs = (n_blocks - b_hist_end + 1) >> 1;
        for (int pi = 0; pi < n_tail_pairs; ++pi) {
            int b0=b_hist_end+pi*2, b1=(b0+1<n_blocks)?(b0+1):-1;
            if (b0*PH_BLK > pos0 + min(M-1, m_tile*16+15)) break;
            load_pair(b0, b1); __syncthreads();
            int sp = s_pos[lane]; process_tile(__ballot_sync(0xffffffffu, sp >= 0 && sp <= p_q)); __syncthreads();
        }
    }
    if (valid_q) {
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0=ni*8+t*2;
            float* op0=split_ws+((size_t)(q_idx*MG_QH+qh_base+g)*SPLITS+split_id)*MG_ATTN_STRIDE;
            float* op1=split_ws+((size_t)(q_idx*MG_QH+qh_base+g+8)*SPLITS+split_id)*MG_ATTN_STRIDE;
            op0[d0]=oa[ni][0]; op0[d0+1]=oa[ni][1]; op1[d0]=oa[ni][2]; op1[d0+1]=oa[ni][3];
        }
        if (t == 0) {
            float* op0=split_ws+((size_t)(q_idx*MG_QH+qh_base+g)*SPLITS+split_id)*MG_ATTN_STRIDE;
            float* op1=split_ws+((size_t)(q_idx*MG_QH+qh_base+g+8)*SPLITS+split_id)*MG_ATTN_STRIDE;
            op0[MG_HD]=m0; op0[MG_HD+1]=l0; op1[MG_HD]=m1; op1[MG_HD+1]=l1;
        }
    }
}

// Bank-conflict-free SWA prefill (6.27 ms / 39L vs 7.96 ms before!)
template <int SPLITS, int QT_CTA>
__launch_bounds__(QT_CTA * 32)
__global__ void pf_attn_swa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_bf16,
    const __nv_bfloat16* __restrict__ v_bf16, const int* __restrict__ pos0_dev,
    float* __restrict__ split_ws, int M)
{
    const int split_id = blockIdx.x, kv_h = blockIdx.y, m_tile = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q_idx = m_tile * QT_CTA + warp, qh_base = kv_h * 16;
    const int pos0 = *pos0_dev, hi_all = pos0 + M - 1, lo_all = max(0, pos0 - (MG_SWA_WIN - 1));
    const int total_k = hi_all - lo_all + 1;
    const int per = ((total_k + SPLITS - 1) / SPLITS + 31) & ~31;
    const int k_begin = lo_all + split_id * per, k_end = min(hi_all + 1, k_begin + per);
    if (k_begin >= k_end) {
        if (q_idx < M && lane == 0) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
            }
        }
        return;
    }
    __shared__ uint16_t s_k[32][MG_HD + 8];
    __shared__ uint16_t s_vt[MG_HD][34];
    uint32_t qa[8][4];
    if (q_idx < M) {
        const __nv_bfloat16* qb = q + (size_t)q_idx * MG_QDIM + qh_base * MG_HD;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
            float2 f0 = __bfloat1622float2(__ldg(r0+0)), f1 = __bfloat1622float2(__ldg(r1+0)), f2 = __bfloat1622float2(__ldg(r0+4)), f3 = __bfloat1622float2(__ldg(r1+4));
            qa[ki][0] = pack_bf16x2(f0.x*MG_ATTN_SCALE, f0.y*MG_ATTN_SCALE); qa[ki][1] = pack_bf16x2(f1.x*MG_ATTN_SCALE, f1.y*MG_ATTN_SCALE);
            qa[ki][2] = pack_bf16x2(f2.x*MG_ATTN_SCALE, f2.y*MG_ATTN_SCALE); qa[ki][3] = pack_bf16x2(f3.x*MG_ATTN_SCALE, f3.y*MG_ATTN_SCALE);
        }
    }
    float oa[16][4] = {}; float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const int p_q = pos0 + min(q_idx, M - 1), my_lo = max(0, p_q - (MG_SWA_WIN - 1));
    const int eff_beg = max(k_begin, max(0, pos0 + m_tile * QT_CTA - (MG_SWA_WIN - 1)));
    const int eff_end = min(k_end, pos0 + min(M - 1, m_tile * QT_CTA + QT_CTA - 1) + 1);
    const int loop_beg = (eff_beg / 32) * 32;
    for (int p0 = loop_beg; p0 < eff_end; p0 += 32) {
        const int cnt = min(32, eff_end - p0);
        for (int idx = tid; idx < 32 * 16; idx += QT_CTA * 32) {
            int kt = idx >> 4, c8 = (idx & 15) << 3;
            if (kt < cnt && (p0 + kt) >= eff_beg) {
                int slot = (p0 + kt) & MG_SWA_MASK;
                uint4 kv = *reinterpret_cast<const uint4*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + c8);
                uint4 vv = *reinterpret_cast<const uint4*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + c8);
                *reinterpret_cast<uint4*>(&s_k[kt][c8]) = kv;
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(&vv);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[c8 + c][kt] = vp[c];
            } else {
                *reinterpret_cast<uint4*>(&s_k[kt][c8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[c8 + c][kt] = 0;
            }
        }
        __syncthreads();
        if (q_idx < M) {
            int tk_beg = max(0, max(my_lo, eff_beg) - p0), tk_end = min(cnt, p_q - p0 + 1);
            if (tk_beg < tk_end) {
                float sc[4][4] = {};
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int k0 = ki * 16 + t * 2;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) { int key=ni*8+g; uint32_t b[2]={*reinterpret_cast<const uint32_t*>(&s_k[key][k0]),*reinterpret_cast<const uint32_t*>(&s_k[key][k0+8])}; mma_bf16_m16n8k16(sc[ni],qa[ki],b); }
                }
                float rmax0=m0, rmax1=m1;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kc0=ni*8+t*2, kc1=kc0+1; bool v0=(kc0>=tk_beg && kc0<tk_end), v1=(kc1>=tk_beg && kc1<tk_end);
                    sc[ni][0]=v0?sc[ni][0]:-1e30f; sc[ni][1]=v1?sc[ni][1]:-1e30f; sc[ni][2]=v0?sc[ni][2]:-1e30f; sc[ni][3]=v1?sc[ni][3]:-1e30f;
                    rmax0=fmaxf(rmax0,fmaxf(sc[ni][0],sc[ni][1])); rmax1=fmaxf(rmax1,fmaxf(sc[ni][2],sc[ni][3]));
                }
                rmax0=fmaxf(rmax0,__shfl_xor_sync(0xffffffffu,rmax0,1)); rmax0=fmaxf(rmax0,__shfl_xor_sync(0xffffffffu,rmax0,2));
                rmax1=fmaxf(rmax1,__shfl_xor_sync(0xffffffffu,rmax1,1)); rmax1=fmaxf(rmax1,__shfl_xor_sync(0xffffffffu,rmax1,2));
                float al0=(l0==0.0f)?0.0f:__expf(m0-rmax0), al1=(l1==0.0f)?0.0f:__expf(m1-rmax1), sum0=0.0f, sum1=0.0f; uint32_t pa[2][4];
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int kc0=ni*8+t*2, kc1=kc0+1; bool v0=(kc0>=tk_beg && kc0<tk_end), v1=(kc1>=tk_beg && kc1<tk_end);
                    float w00=v0?__expf(sc[ni][0]-rmax0):0.0f, w01=v1?__expf(sc[ni][1]-rmax0):0.0f, w10=v0?__expf(sc[ni][2]-rmax1):0.0f, w11=v1?__expf(sc[ni][3]-rmax1):0.0f;
                    sum0+=w00+w01; sum1+=w10+w11;
                    pa[ni>>1][((ni&1)<<1)+0]=pack_bf16x2(w00,w01); pa[ni>>1][((ni&1)<<1)+1]=pack_bf16x2(w10,w11);
                }
                sum0+=__shfl_xor_sync(0xffffffffu,sum0,1); sum0+=__shfl_xor_sync(0xffffffffu,sum0,2);
                sum1+=__shfl_xor_sync(0xffffffffu,sum1,1); sum1+=__shfl_xor_sync(0xffffffffu,sum1,2);
                l0=fmaf(l0,al0,sum0); m0=rmax0; l1=fmaf(l1,al1,sum1); m1=rmax1;
                #pragma unroll
                for (int ni = 0; ni < 16; ++ni) {
                    oa[ni][0]*=al0; oa[ni][1]*=al0; oa[ni][2]*=al1; oa[ni][3]*=al1; int dim=ni*8+g;
                    uint32_t b0[2]={*reinterpret_cast<const uint32_t*>(&s_vt[dim][t*2]),*reinterpret_cast<const uint32_t*>(&s_vt[dim][t*2+8])};
                    uint32_t b1[2]={*reinterpret_cast<const uint32_t*>(&s_vt[dim][16+t*2]),*reinterpret_cast<const uint32_t*>(&s_vt[dim][16+t*2+8])};
                    mma_bf16_m16n8k16(oa[ni],pa[0],b0); mma_bf16_m16n8k16(oa[ni],pa[1],b1);
                }
            }
        }
        __syncthreads();
    }
    if (q_idx < M) {
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0=ni*8+t*2;
            float* op0=split_ws+((size_t)(q_idx*MG_QH+qh_base+g)*SPLITS+split_id)*MG_ATTN_STRIDE;
            float* op1=split_ws+((size_t)(q_idx*MG_QH+qh_base+g+8)*SPLITS+split_id)*MG_ATTN_STRIDE;
            op0[d0]=oa[ni][0]; op0[d0+1]=oa[ni][1]; op1[d0]=oa[ni][2]; op1[d0+1]=oa[ni][3];
        }
        if (t == 0) {
            float* op0=split_ws+((size_t)(q_idx*MG_QH+qh_base+g)*SPLITS+split_id)*MG_ATTN_STRIDE;
            float* op1=split_ws+((size_t)(q_idx*MG_QH+qh_base+g+8)*SPLITS+split_id)*MG_ATTN_STRIDE;
            op0[MG_HD]=m0; op0[MG_HD+1]=l0; op1[MG_HD]=m1; op1[MG_HD+1]=l1;
        }
    }
}

struct PfLtPlan {
    bool ready = false;
    int  N = 0, K = 0, M = 0;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr, lD = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

inline void pf_init_lt_plan(PfLtPlan& p, cublasLtHandle_t lt, void* ws, size_t ws_sz, cudaStream_t s,
                            int N, int K, int M, const void* wq, const void* ws_sf,
                            const void* xq, const void* xs_sf, void* d_bf16)
{
    if (p.ready) return;
    p.N = N; p.K = K; p.M = M;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws_sf, sizeof(ws_sf));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs_sf, sizeof(xs_sf));
    cublasLtMatrixLayoutCreate(&p.lA, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&p.lB, CUDA_R_4F_E2M1, K, M, K);
    cublasLtMatrixLayoutCreate(&p.lC, CUDA_R_16BF, N, M, N);
    cublasLtMatrixLayoutCreate(&p.lD, CUDA_R_16BF, N, M, N);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
    cublasLtMatmulHeuristicResult_t heur[64];
    int ret = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, p.desc, p.lA, p.lB, p.lC, p.lD, pref, 64, heur, &ret);
    float alpha = 1.0f, beta = 0.0f, best = 1e9f; int best_i = 0;
    for (int i = 0; i < ret; ++i) {
        if (cublasLtMatmul(lt, p.desc, &alpha, wq, p.lA, xq, p.lB, &beta, d_bf16, p.lC, d_bf16, p.lD, &heur[i].algo, ws, ws_sz, s) != CUBLAS_STATUS_SUCCESS) continue;
        cudaEvent_t ea, eb; cudaEventCreate(&ea); cudaEventCreate(&eb);
        cudaEventRecord(ea, s);
        for (int it = 0; it < 4; ++it)
            cublasLtMatmul(lt, p.desc, &alpha, wq, p.lA, xq, p.lB, &beta, d_bf16, p.lC, d_bf16, p.lD, &heur[i].algo, ws, ws_sz, s);
        cudaEventRecord(eb, s); cudaEventSynchronize(eb);
        float ms = 0; cudaEventElapsedTime(&ms, ea, eb);
        cudaEventDestroy(ea); cudaEventDestroy(eb);
        if (ms < best) { best = ms; best_i = i; }
    }
    if (ret == 0 || best > 1e8f) {
        fprintf(stderr, "[cuBLASLt-FP4] No valid algo for N=%d K=%d M=%d (ret=%d)\n", N, K, M, ret);
        std::exit(1);
    }
    p.algo = heur[best_i].algo;
    p.ready = true;
    cublasLtMatmulPreferenceDestroy(pref);
}

// ============================================================================
// Blackwell sm_120a FP8 E4M3 (m16n8k32) Unified Prefill Attention (PHOTON + SWA)
// Verified parity: PHOTON cos=0.999836, SWA cos=0.999331 vs BF16!
// Saturation-free per-head vs_max scaling keeps P*vs strictly in [0, 448].
// ============================================================================
__device__ __forceinline__ void pf_mma_e4m3_m16n8k32(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint16_t pf_pack_e4m3x2(float a, float b) {
    return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t pf_pack_e4m3x4(float a, float b, float c, float d) {
    return (uint32_t)pf_pack_e4m3x2(a, b) | ((uint32_t)pf_pack_e4m3x2(c, d) << 16);
}
__device__ __forceinline__ void pf_pack_p_to_a_m16n8k32(
    const uint16_t (&p0)[4], const uint16_t (&p1)[4], int g, int t, uint32_t (&pa)[4])
{
    int src = g * 4 + (t & 1) * 2;
    #pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
        uint32_t u0a = (uint32_t)p0[hi*2+0] | ((uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)p0[hi*2+0], 1) << 16);
        uint32_t u0b = (uint32_t)p0[hi*2+1] | ((uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)p0[hi*2+1], 1) << 16);
        uint32_t u1a = (uint32_t)p1[hi*2+0] | ((uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)p1[hi*2+0], 1) << 16);
        uint32_t u1b = (uint32_t)p1[hi*2+1] | ((uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)p1[hi*2+1], 1) << 16);
        uint32_t c0a = __shfl_sync(0xffffffffu, u0a, src), c0b = __shfl_sync(0xffffffffu, u0b, src);
        uint32_t c1a = __shfl_sync(0xffffffffu, u1a, src), c1b = __shfl_sync(0xffffffffu, u1b, src);
        pa[hi*2+0] = (t & 2) ? c0b : c0a;
        pa[hi*2+1] = (t & 2) ? c1b : c1a;
    }
}

__global__ void pf_dq_photon_e4m3_kernel(
    MgPhotonLayer pl, const int* __restrict__ pos0_dev, const int* __restrict__ sel_ids,
    uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v,
    float* __restrict__ out_ks, float* __restrict__ out_vs, float* __restrict__ vs_max,
    int M, int top_blk, int min_sparse_blk, int max_out_keys, int n_valid)
{
    const int bi = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x;
    const int key_in_blk = tid >> 4, sub = tid & 15, d0 = sub * 8;
    const int pos0 = *pos0_dev, vis_end = pos0 + M;
    const int n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
    const bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
    const int nb_hist = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : b_hist_end;
    const int nb_tail = n_blocks - b_hist_end;
    if (bi >= nb_hist + nb_tail) return;
    const int b = (bi < nb_hist) ? (sparse ? sel_ids[(size_t)kh * PH_MAX_SEL_BLK + bi] : bi) : (b_hist_end + (bi - nb_hist));
    const int p = b * PH_BLK + key_in_blk, dst_key = bi * PH_BLK + key_in_blk;
    if (dst_key >= max_out_keys) return;
    uint8_t* kd = out_k + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    uint8_t* vd = out_v + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    if (p < 0 || p >= vis_end) {
        *reinterpret_cast<uint2*>(kd) = make_uint2(0,0);
        *reinterpret_cast<uint2*>(vd) = make_uint2(0,0);
        if (sub == 0) { out_ks[(size_t)kh*max_out_keys+dst_key] = 0.0f; out_vs[(size_t)kh*max_out_keys+dst_key] = 0.0f; }
        return;
    }
    static constexpr float c4[8] = {0.1284f,0.3881f,0.6568f,0.9424f,1.2562f,1.6180f,2.0690f,2.7326f};
    static constexpr float c3[4] = {0.2450942f,0.7560053f,1.3439093f,2.1519927f};
    bool edge = (p < PH_ES) || ((pos0 + n_valid - 1 - p) < PH_ER);
    int eslot = edge ? ph_edge_slot(p) : 0;
    float my_vs = 0.0f;
    if (edge && pl.ep[eslot] == p) {
        size_t eoff = ((size_t)kh * PH_CAP + eslot) * MG_HD + d0;
        uint4 kv = *reinterpret_cast<const uint4*>(pl.ek + eoff), vv = *reinterpret_cast<const uint4*>(pl.ev + eoff);
        const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
        const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
        float kf[8], vf[8], kam = 0.0f, vam = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f=__bfloat1622float2(kp2[i]); kf[i*2]=f.x; kf[i*2+1]=f.y; kam=fmaxf(kam,fmaxf(fabsf(f.x),fabsf(f.y)));
            float2 g=__bfloat1622float2(vp2[i]); vf[i*2]=g.x; vf[i*2+1]=g.y; vam=fmaxf(vam,fmaxf(fabsf(g.x),fabsf(g.y)));
        }
        #pragma unroll
        for (int s = 8; s > 0; s >>= 1) { kam=fmaxf(kam,__shfl_xor_sync(0xffffffffu,kam,s)); vam=fmaxf(vam,__shfl_xor_sync(0xffffffffu,vam,s)); }
        float ks = (kam > 0.0f) ? (kam / 448.0f) : 1.0f, iks = 1.0f / ks;
        float vs = (vam > 0.0f) ? (vam / 448.0f) : 1.0f, ivs = 1.0f / vs;
        *reinterpret_cast<uint2*>(kd) = make_uint2(pf_pack_e4m3x4(kf[0]*iks,kf[1]*iks,kf[2]*iks,kf[3]*iks), pf_pack_e4m3x4(kf[4]*iks,kf[5]*iks,kf[6]*iks,kf[7]*iks));
        *reinterpret_cast<uint2*>(vd) = make_uint2(pf_pack_e4m3x4(vf[0]*ivs,vf[1]*ivs,vf[2]*ivs,vf[3]*ivs), pf_pack_e4m3x4(vf[4]*ivs,vf[5]*ivs,vf[6]*ivs,vf[7]*ivs));
        my_vs = vs;
        if (sub == 0) { out_ks[(size_t)kh*max_out_keys+dst_key] = ks * MG_ATTN_SCALE; out_vs[(size_t)kh*max_out_keys+dst_key] = vs; }
    } else {
        size_t tok = (size_t)kh * pl.max_ctx + p;
        uint32_t kw = reinterpret_cast<const uint32_t*>(pl.k4 + tok * PH_K_BYTES)[sub];
        const uint8_t* vp = pl.v3 + tok * PH_V_BYTES;
        uint16_t lo = *reinterpret_cast<const uint16_t*>(vp + sub * 2); uint8_t hi = vp[32 + sub];
        float kf[8], vf[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unsigned i0=(kw>>(8*i))&0xFu, i1=(kw>>(8*i+4))&0xFu;
            kf[i*2]=((i0&8)?c4[i0&7]:-c4[i0&7])*160.0f; kf[i*2+1]=((i1&8)?c4[i1&7]:-c4[i1&7])*160.0f;
            unsigned v0i=(((hi>>(2*i))&1u)<<2)|((lo>>(4*i))&3u), v1i=(((hi>>(2*i+1))&1u)<<2)|((lo>>(4*i+2))&3u);
            vf[i*2]=((v0i&4)?c3[v0i&3]:-c3[v0i&3])*160.0f; vf[i*2+1]=((v1i&4)?c3[v1i&3]:-c3[v1i&3])*160.0f;
        }
        *reinterpret_cast<uint2*>(kd) = make_uint2(pf_pack_e4m3x4(kf[0],kf[1],kf[2],kf[3]), pf_pack_e4m3x4(kf[4],kf[5],kf[6],kf[7]));
        *reinterpret_cast<uint2*>(vd) = make_uint2(pf_pack_e4m3x4(vf[0],vf[1],vf[2],vf[3]), pf_pack_e4m3x4(vf[4],vf[5],vf[6],vf[7]));
        my_vs = __half2float(pl.vs[tok]) * (1.0f / 160.0f);
        if (sub == 0) { out_ks[(size_t)kh*max_out_keys+dst_key] = __half2float(pl.ks[tok]) * (MG_ATTN_SCALE / 160.0f); out_vs[(size_t)kh*max_out_keys+dst_key] = my_vs; }
    }
    if (sub == 0 && my_vs > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(&vs_max[kh]), __float_as_uint(my_vs));
}

__global__ void pf_quant_swa_e4m3_kernel(
    const __nv_bfloat16* __restrict__ k_ring, const __nv_bfloat16* __restrict__ v_ring,
    const int* __restrict__ pos0_dev,
    uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v,
    float* __restrict__ out_ks, float* __restrict__ out_vs, float* __restrict__ vs_max,
    int M, int max_out_keys)
{
    const int bi = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x;
    const int key_in_blk = tid >> 4, sub = tid & 15, d0 = sub * 8;
    const int pos0 = *pos0_dev;
    const int lo_all = max(0, pos0 - (MG_SWA_WIN - 1)), hi_all = pos0 + M - 1;
    const int dst_key = bi * 16 + key_in_blk, p = lo_all + dst_key;
    if (dst_key >= max_out_keys) return;
    uint8_t* kd = out_k + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    uint8_t* vd = out_v + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    if (p > hi_all) {
        *reinterpret_cast<uint2*>(kd) = make_uint2(0,0); *reinterpret_cast<uint2*>(vd) = make_uint2(0,0);
        if (sub == 0) { out_ks[(size_t)kh*max_out_keys+dst_key] = 0.0f; out_vs[(size_t)kh*max_out_keys+dst_key] = 0.0f; }
        return;
    }
    int slot = p & MG_SWA_MASK;
    uint4 kv = *reinterpret_cast<const uint4*>(k_ring + (size_t)slot * MG_KVDIM + kh * MG_HD + d0);
    uint4 vv = *reinterpret_cast<const uint4*>(v_ring + (size_t)slot * MG_KVDIM + kh * MG_HD + d0);
    const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
    float kf[8], vf[8], kam = 0.0f, vam = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f=__bfloat1622float2(kp2[i]); kf[i*2]=f.x; kf[i*2+1]=f.y; kam=fmaxf(kam,fmaxf(fabsf(f.x),fabsf(f.y)));
        float2 g=__bfloat1622float2(vp2[i]); vf[i*2]=g.x; vf[i*2+1]=g.y; vam=fmaxf(vam,fmaxf(fabsf(g.x),fabsf(g.y)));
    }
    #pragma unroll
    for (int s = 8; s > 0; s >>= 1) { kam=fmaxf(kam,__shfl_xor_sync(0xffffffffu,kam,s)); vam=fmaxf(vam,__shfl_xor_sync(0xffffffffu,vam,s)); }
    float ks = (kam > 0.0f) ? (kam / 448.0f) : 1.0f, iks = 1.0f / ks;
    float vs = (vam > 0.0f) ? (vam / 448.0f) : 1.0f, ivs = 1.0f / vs;
    *reinterpret_cast<uint2*>(kd) = make_uint2(pf_pack_e4m3x4(kf[0]*iks,kf[1]*iks,kf[2]*iks,kf[3]*iks), pf_pack_e4m3x4(kf[4]*iks,kf[5]*iks,kf[6]*iks,kf[7]*iks));
    *reinterpret_cast<uint2*>(vd) = make_uint2(pf_pack_e4m3x4(vf[0]*ivs,vf[1]*ivs,vf[2]*ivs,vf[3]*ivs), pf_pack_e4m3x4(vf[4]*ivs,vf[5]*ivs,vf[6]*ivs,vf[7]*ivs));
    if (sub == 0) {
        out_ks[(size_t)kh*max_out_keys+dst_key] = ks * MG_ATTN_SCALE;
        out_vs[(size_t)kh*max_out_keys+dst_key] = vs;
        if (vs > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(&vs_max[kh]), __float_as_uint(vs));
    }
}

template <bool IS_SWA, int SPLITS>
__launch_bounds__(512)
__global__ void pf_attn_e4m3_unified_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const uint8_t* __restrict__ k_e4m3, const uint8_t* __restrict__ v_e4m3,
    const float* __restrict__ k_sc, const float* __restrict__ v_sc, const float* __restrict__ vs_max,
    const int* __restrict__ pos0_dev, float* __restrict__ split_ws,
    int M, int top_blk, int min_sparse_blk, int max_out_keys)
{
    constexpr int TILE = 32;
    const int split_id = blockIdx.x, kh = blockIdx.y, m_tile = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q_idx = m_tile * 16 + warp;
    const bool valid_q = (q_idx < M);
    const int qh_base = kh * 16;
    const int pos0 = *pos0_dev;
    int n_hist_keys = 0, end_keys = 0, p_q_rel = -1, p_lo_rel = 0;
    if constexpr (IS_SWA) {
        int lo_all = max(0, pos0 - (MG_SWA_WIN - 1)), hi_all = pos0 + M - 1, total_k = hi_all - lo_all + 1;
        int min_lo_t = max(0, pos0 + m_tile * 16 - (MG_SWA_WIN - 1)) - lo_all;
        int max_hi_t = min(hi_all, pos0 + min(M - 1, m_tile * 16 + 15)) - lo_all;
        p_lo_rel = valid_q ? (max(0, pos0 + q_idx - (MG_SWA_WIN - 1)) - lo_all) : 0;
        p_q_rel  = valid_q ? (pos0 + q_idx - lo_all) : -1;
        int span = max_hi_t - min_lo_t + 1;
        int per = ((span + SPLITS - 1) / SPLITS + TILE - 1) & ~(TILE - 1);
        int sb = min_lo_t + split_id * per, se = min(min(total_k, max_hi_t + 1), sb + per);
        if (sb >= se) {
            if (valid_q && lane == 0) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                    op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
                }
            }
            return;
        }
        n_hist_keys = sb; end_keys = se;
    } else {
        (void)p_lo_rel;
        int vis_end = pos0 + M, n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
        bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
        int nb_hist = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : b_hist_end;
        int nb_tail = n_blocks - b_hist_end;
        n_hist_keys = nb_hist * PH_BLK;
        end_keys = min((nb_hist + nb_tail) * PH_BLK, n_hist_keys + ((pos0 + min(M - 1, m_tile * 16 + 15)) - b_hist_end * PH_BLK + 1));
        p_q_rel = valid_q ? (n_hist_keys + (pos0 + q_idx) - b_hist_end * PH_BLK) : -1;
    }
    __shared__ uint8_t s_k[TILE][MG_HD + 16];
    __shared__ uint8_t s_vt[MG_HD][TILE + 4];
    __shared__ float   s_ks[TILE], s_vs[TILE];
    const float vs_max_h = vs_max[kh], p_mul = (vs_max_h > 0.0f) ? (448.0f / vs_max_h) : 0.0f;
    uint32_t qa[4][4]; float qsc0 = 1.0f, qsc1 = 1.0f;
    if (valid_q) {
        const __nv_bfloat16* qb = q_bf16 + (size_t)(q_idx * MG_QH + qh_base) * MG_HD;
        float qr0[32], qr1[32], am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k0 = ki * 32 + t * 4;
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
            float2 a0=__bfloat1622float2(__ldg(r0+0)), a1=__bfloat1622float2(__ldg(r0+1)), a2=__bfloat1622float2(__ldg(r0+8)), a3=__bfloat1622float2(__ldg(r0+9));
            float2 b0=__bfloat1622float2(__ldg(r1+0)), b1=__bfloat1622float2(__ldg(r1+1)), b2=__bfloat1622float2(__ldg(r1+8)), b3=__bfloat1622float2(__ldg(r1+9));
            qr0[ki*8+0]=a0.x; qr0[ki*8+1]=a0.y; qr0[ki*8+2]=a1.x; qr0[ki*8+3]=a1.y;
            qr0[ki*8+4]=a2.x; qr0[ki*8+5]=a2.y; qr0[ki*8+6]=a3.x; qr0[ki*8+7]=a3.y;
            qr1[ki*8+0]=b0.x; qr1[ki*8+1]=b0.y; qr1[ki*8+2]=b1.x; qr1[ki*8+3]=b1.y;
            qr1[ki*8+4]=b2.x; qr1[ki*8+5]=b2.y; qr1[ki*8+6]=b3.x; qr1[ki*8+7]=b3.y;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { am0 = fmaxf(am0, fabsf(qr0[ki*8+i])); am1 = fmaxf(am1, fabsf(qr1[ki*8+i])); }
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        qsc0 = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f; float iq0 = 1.0f / qsc0;
        qsc1 = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f; float iq1 = 1.0f / qsc1;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            qa[ki][0] = pf_pack_e4m3x4(qr0[ki*8+0]*iq0, qr0[ki*8+1]*iq0, qr0[ki*8+2]*iq0, qr0[ki*8+3]*iq0);
            qa[ki][1] = pf_pack_e4m3x4(qr1[ki*8+0]*iq1, qr1[ki*8+1]*iq1, qr1[ki*8+2]*iq1, qr1[ki*8+3]*iq1);
            qa[ki][2] = pf_pack_e4m3x4(qr0[ki*8+4]*iq0, qr0[ki*8+5]*iq0, qr0[ki*8+6]*iq0, qr0[ki*8+7]*iq0);
            qa[ki][3] = pf_pack_e4m3x4(qr1[ki*8+4]*iq1, qr1[ki*8+5]*iq1, qr1[ki*8+6]*iq1, qr1[ki*8+7]*iq1);
        }
    }
    const uint8_t* kb_head = k_e4m3 + (size_t)kh * max_out_keys * MG_HD;
    const uint8_t* vb_head = v_e4m3 + (size_t)kh * max_out_keys * MG_HD;
    const float* ksh = k_sc + (size_t)kh * max_out_keys;
    const float* vsh = v_sc + (size_t)kh * max_out_keys;
    float oa[16][4] = {}; float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    auto step_tile = [&](int kb, int cnt, int tk_beg, int tk_end) {
        if (tid < TILE) { s_ks[tid] = (tid < cnt) ? ksh[kb + tid] : 0.0f; s_vs[tid] = (tid < cnt) ? (vsh[kb + tid] * p_mul) : 0.0f; }
        for (int idx = tid; idx < TILE * 8; idx += 512) {
            int kt = idx >> 3, c16 = (idx & 7) << 4;
            if (kt < cnt) {
                uint4 kv = *reinterpret_cast<const uint4*>(kb_head + (size_t)(kb + kt) * MG_HD + c16);
                uint4 vv = *reinterpret_cast<const uint4*>(vb_head + (size_t)(kb + kt) * MG_HD + c16);
                *reinterpret_cast<uint4*>(&s_k[kt][c16]) = kv;
                const uint8_t* vp = reinterpret_cast<const uint8_t*>(&vv);
                #pragma unroll
                for (int c = 0; c < 16; ++c) s_vt[c16 + c][kt] = vp[c];
            } else {
                *reinterpret_cast<uint4*>(&s_k[kt][c16]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 16; ++c) s_vt[c16 + c][kt] = 0;
            }
        }
        __syncthreads();
        if (valid_q && tk_beg < tk_end) {
            float sc[4][4] = {};
            #pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                int k0 = ki * 32 + t * 4;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int key = ni * 8 + g;
                    uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_k[key][k0]), *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 16]) };
                    pf_mma_e4m3_m16n8k32(sc[ni], qa[ki], b);
                }
            }
            float rmax0 = m0, rmax1 = m1;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
                float ks0 = s_ks[kc0], ks1 = s_ks[kc1];
                bool v0 = (kc0 >= tk_beg && kc0 < tk_end), v1 = (kc1 >= tk_beg && kc1 < tk_end);
                sc[ni][0] = v0 ? (sc[ni][0] * ks0 * qsc0) : -1e30f;
                sc[ni][1] = v1 ? (sc[ni][1] * ks1 * qsc0) : -1e30f;
                sc[ni][2] = v0 ? (sc[ni][2] * ks0 * qsc1) : -1e30f;
                sc[ni][3] = v1 ? (sc[ni][3] * ks1 * qsc1) : -1e30f;
                rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1]));
                rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
            }
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1)); rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1)); rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
            float al0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - rmax0), al1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - rmax1);
            float sum0 = 0.0f, sum1 = 0.0f; uint16_t p0[4], p1[4]; uint32_t pa[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int kc0 = r * 8 + t * 2, kc1 = kc0 + 1;
                bool v0 = (kc0 >= tk_beg && kc0 < tk_end), v1 = (kc1 >= tk_beg && kc1 < tk_end);
                float w00 = v0 ? __expf(sc[r][0] - rmax0) : 0.0f, w01 = v1 ? __expf(sc[r][1] - rmax0) : 0.0f;
                float w10 = v0 ? __expf(sc[r][2] - rmax1) : 0.0f, w11 = v1 ? __expf(sc[r][3] - rmax1) : 0.0f;
                sum0 += w00 + w01; sum1 += w10 + w11;
                float vs0 = s_vs[kc0], vs1 = s_vs[kc1];
                p0[r] = pf_pack_e4m3x2(w00 * vs0, w01 * vs1); p1[r] = pf_pack_e4m3x2(w10 * vs0, w11 * vs1);
            }
            pf_pack_p_to_a_m16n8k32(p0, p1, g, t, pa);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            l0 = fmaf(l0, al0, sum0); m0 = rmax0; l1 = fmaf(l1, al1, sum1); m1 = rmax1;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                oa[ni][0] *= al0; oa[ni][1] *= al0; oa[ni][2] *= al1; oa[ni][3] *= al1;
                int dim = ni * 8 + g;
                uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[dim][t*4]), *reinterpret_cast<const uint32_t*>(&s_vt[dim][t*4 + 16]) };
                pf_mma_e4m3_m16n8k32(oa[ni], pa, b);
            }
        }
        __syncthreads();
    };
    if constexpr (IS_SWA) {
        for (int kb = n_hist_keys; kb < end_keys; kb += TILE) {
            int cnt = min(TILE, end_keys - kb);
            step_tile(kb, cnt, max(0, p_lo_rel - kb), min(cnt, p_q_rel - kb + 1));
        }
    } else {
        int n_tiles_hist = (n_hist_keys + TILE - 1) / TILE;
        for (int ti = split_id; ti < n_tiles_hist; ti += SPLITS) {
            int kb = ti * TILE, cnt = min(TILE, n_hist_keys - kb);
            step_tile(kb, cnt, 0, cnt);
        }
        if (split_id == SPLITS - 1) {
            for (int kb = n_hist_keys; kb < end_keys; kb += TILE) {
                int cnt = min(TILE, end_keys - kb);
                step_tile(kb, cnt, 0, (kb <= p_q_rel) ? min(cnt, p_q_rel - kb + 1) : 0);
            }
        }
    }
    if (valid_q) {
        float unscale = vs_max_h * (1.0f / 448.0f);
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0 = ni * 8 + t * 2;
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[d0] = oa[ni][0] * unscale; op0[d0 + 1] = oa[ni][1] * unscale;
            op1[d0] = oa[ni][2] * unscale; op1[d0 + 1] = oa[ni][3] * unscale;
        }
        if (t == 0) {
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[MG_HD] = m0; op0[MG_HD + 1] = l0; op1[MG_HD] = m1; op1[MG_HD + 1] = l1;
        }
    }
}

// Swizzle safetensors row-major UE4M3 weight_scale [N_sub, K/16] directly into cuBLASLt 128x4 layout!
__global__ void pf_swizzle_ws_to_lt_kernel(
    const uint8_t* __restrict__ src_s, uint8_t* __restrict__ dst_s, int N_sub, int K, int row_off)
{
    int r_loc = blockIdx.y * 16 + threadIdx.x;
    int kk = blockIdx.x;
    if (r_loc >= N_sub) return;
    int K64 = K >> 6, r = row_off + r_loc, rb = r >> 7, r_in = r & 127;
    size_t soff = ((size_t)rb * K64 + kk) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4;
    *reinterpret_cast<uint32_t*>(dst_s + soff) =
        *reinterpret_cast<const uint32_t*>(src_s + (size_t)r_loc * (K >> 4) + kk * 4);
}

// ============================================================================
// Native cuBLASLt Layout Decode Kernels (ZERO unpack in prefill, ~1,258 GB/s cold-HBM!)
// ============================================================================
__device__ __forceinline__ void pf_cp16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void pf_cp4(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"((uint32_t)__cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void pf_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N> __device__ __forceinline__ void pf_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

__device__ __forceinline__ uint32_t pf_ld_lt_ws(const uint8_t* __restrict__ w_sf, int r, int K64, int kk) {
    int rb = r >> 7, r_in = r & 127;
    size_t soff = ((size_t)rb * K64 + kk) * 512 + (r_in & 31) * 16 + (r_in >> 5) * 4;
    return __ldcs(reinterpret_cast<const uint32_t*>(w_sf + soff));
}

template <int TOK_BLOCKS, int WARPS, int SPLIT_K, bool USE_QKV_SCALES>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_splitk_lt_smem128_kernel(
    const uint8_t* __restrict__ w_rm, const uint8_t* __restrict__ w_sf,
    const uint2* __restrict__ x_q, const uint32_t* __restrict__ x_s,
    const float* __restrict__ row_scales, float weight_scale_2, float4 qkvg_scales,
    float* __restrict__ out_partial, int N_out, int K, int M_valid)
{
    constexpr int KC = 4;
    const int n_tiles = N_out >> 4, K64 = K >> 6, rq = K >> 1;
    const int k_per = K64 / SPLIT_K, sk = blockIdx.y, k_beg = sk * k_per;
    const int k_end = (sk + 1 == SPLIT_K) ? K64 : (k_beg + k_per);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int s_lane = g + (t & 1) * 8, tile = blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;
    __shared__ uint8_t s_w[WARPS][16][128];
    float acc[TOK_BLOCKS][4] = {};
    int rb = tile * 16;
    for (int k0 = k_beg; k0 < k_end; k0 += KC) {
        int rem = min(KC, k_end - k0), bytes = rem * 32;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int idx = i * 32 + lane, r = idx >> 3, off = (idx & 7) << 4;
            *reinterpret_cast<uint4*>(&s_w[warp][r][off]) = (off < bytes) ? __ldcs(reinterpret_cast<const uint4*>(w_rm + (size_t)(rb + r) * rq + k0 * 32 + off)) : make_uint4(0,0,0,0);
        }
        __syncwarp();
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            if (k0 + kc >= k_end) break;
            uint32_t aa[4] = {
                *reinterpret_cast<const uint32_t*>(&s_w[warp][g + 0][kc * 32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_w[warp][g + 8][kc * 32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_w[warp][g + 0][kc * 32 + 16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_w[warp][g + 8][kc * 32 + 16 + t * 4])
            };
            uint32_t sr = (lane < 16) ? pf_ld_lt_ws(w_sf, rb + lane, K64, k0 + kc) : 0u;
            uint32_t sfa = __shfl_sync(0xffffffffu, sr, s_lane);
            #pragma unroll
            for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
                uint2 bv = __ldg(x_q + ((size_t)tb * K64 + k0 + kc) * 32 + lane);
                uint32_t bb[2] = {bv.x, bv.y};
                uint32_t sfb = __shfl_sync(0xffffffffu, (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + k0 + kc) * 8 + lane) : 0u, g);
                mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sfb);
            }
        }
        __syncwarp();
    }
    const int row_base = tile * 16, r0 = row_base + g, r1 = r0 + 8;
    float w2 = weight_scale_2;
    if constexpr (USE_QKV_SCALES) {
        if (N_out == 8704) {
            if (row_base < 4096) w2 = qkvg_scales.x;
            else if (row_base < 4352) w2 = qkvg_scales.y;
            else if (row_base < 4608) w2 = qkvg_scales.z;
            else w2 = qkvg_scales.w;
        } else {
            if (row_base < 4096) w2 = qkvg_scales.x;
            else if (row_base < 5120) w2 = qkvg_scales.y;
            else w2 = qkvg_scales.z;
        }
    }
    float* dst = out_partial + (size_t)sk * M_valid * N_out;
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        int c0 = tb * 8 + t * 2, c1 = c0 + 1;
        if (c0 < M_valid) { float s0 = row_scales[c0] * w2; dst[(size_t)c0*N_out+r0]=acc[tb][0]*s0; dst[(size_t)c0*N_out+r1]=acc[tb][2]*s0; }
        if (c1 < M_valid) { float s1 = row_scales[c1] * w2; dst[(size_t)c1*N_out+r0]=acc[tb][1]*s1; dst[(size_t)c1*N_out+r1]=acc[tb][3]*s1; }
    }
}

template <int TOK_BLOCKS, int WARPS, int KC>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_swiglu_quant_lt_cpasync_kernel(
    const uint8_t* __restrict__ w_rm, const uint8_t* __restrict__ w_sf,
    const uint2* __restrict__ x_q, const uint32_t* __restrict__ x_s,
    const float* __restrict__ rs, float g_s2, float u_s2, float out_s,
    uint2* __restrict__ oxq, uint32_t* __restrict__ oxs, float* __restrict__ ors,
    int I_dim, int K, int M_valid)
{
    constexpr int BPR = KC * 32, U4_TOT = 16 * (BPR / 16);
    const int n_tiles = I_dim >> 4, K64 = K >> 6, rq = K >> 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int g = lane >> 2, t = lane & 3, s_lane = g + (t & 1) * 8;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;
    __shared__ uint8_t  s_wg[WARPS][2][16][BPR], s_wu[WARPS][2][16][BPR];
    __shared__ uint32_t s_gs[WARPS][2][KC][16],  s_us[WARPS][2][KC][16];
    float ag[TOK_BLOCKS][4] = {}, au[TOK_BLOCKS][4] = {};
    int rgb = tile * 16, rub = (tile + n_tiles) * 16;
    auto issue = [&](int st, int k0) {
        int rb_g = rgb >> 7, rin_g = rgb & 127, rb_u = rub >> 7, rin_u = rub & 127;
        #pragma unroll
        for (int idx = lane; idx < U4_TOT; idx += 32) {
            int r = idx / (BPR / 16), off = (idx % (BPR / 16)) * 16;
            pf_cp16(&s_wg[warp][st][r][off], w_rm + (size_t)(rgb + r) * rq + k0 * 32 + off);
            pf_cp16(&s_wu[warp][st][r][off], w_rm + (size_t)(rub + r) * rq + k0 * 32 + off);
        }
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            if (lane < 16) {
                int rg = rin_g + lane, ru = rin_u + lane;
                pf_cp4(&s_gs[warp][st][kc][lane], w_sf + ((size_t)rb_g * K64 + k0 + kc) * 512 + (rg & 31) * 16 + (rg >> 5) * 4);
                pf_cp4(&s_us[warp][st][kc][lane], w_sf + ((size_t)rb_u * K64 + k0 + kc) * 512 + (ru & 31) * 16 + (ru >> 5) * 4);
            }
        }
        pf_cp_commit();
    };
    const int n_st = K64 / KC;
    issue(0, 0); if (n_st > 1) issue(1, KC);
    for (int si = 0; si < n_st; ++si) {
        int cur = si & 1;
        if (si + 1 < n_st) pf_cp_wait<1>(); else pf_cp_wait<0>();
        __syncwarp();
        int k0 = si * KC;
        #pragma unroll
        for (int kc = 0; kc < KC; ++kc) {
            uint32_t ga[4] = {
                *reinterpret_cast<const uint32_t*>(&s_wg[warp][cur][g + 0][kc * 32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_wg[warp][cur][g + 8][kc * 32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_wg[warp][cur][g + 0][kc * 32 + 16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_wg[warp][cur][g + 8][kc * 32 + 16 + t * 4])
            };
            uint32_t ua[4] = {
                *reinterpret_cast<const uint32_t*>(&s_wu[warp][cur][g + 0][kc * 32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_wu[warp][cur][g + 8][kc * 32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_wu[warp][cur][g + 0][kc * 32 + 16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_wu[warp][cur][g + 8][kc * 32 + 16 + t * 4])
            };
            uint32_t sfag = s_gs[warp][cur][kc][s_lane], sfau = s_us[warp][cur][kc][s_lane];
            #pragma unroll
            for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
                uint2 bv = __ldg(x_q + ((size_t)tb * K64 + k0 + kc) * 32 + lane);
                uint32_t bb[2] = {bv.x, bv.y};
                uint32_t sfb = __shfl_sync(0xffffffffu, (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + k0 + kc) * 8 + lane) : 0u, g);
                mma_nvfp4_m16n8k64(ag[tb], ga, bb, sfag, sfb);
                mma_nvfp4_m16n8k64(au[tb], ua, bb, sfau, sfb);
            }
        }
        __syncwarp();
        if (si + 2 < n_st) issue(cur, (si + 2) * KC);
    }
    const int I64 = I_dim >> 6, o_kk = tile >> 2, o_tq = tile & 3;
    const int off_lo = (o_tq & 1) * 4 + (o_tq >> 1), off_hi = off_lo + 2;
    const float inv_gs = 1.0f / out_s;
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        if (tile == 0 && g == 0) {
            int c0 = tb * 8 + t * 2, c1 = c0 + 1;
            ors[c0] = (c0 < M_valid) ? out_s : 0.0f;
            ors[c1] = (c1 < M_valid) ? out_s : 0.0f;
        }
        #pragma unroll
        for (int sub_c = 0; sub_c < 2; ++sub_c) {
            int c = tb * 8 + t * 2 + sub_c, g_q = t * 2 + sub_c;
            uint32_t q_lo32 = 0u, q_hi32 = 0u; uint8_t s_byte = 0u;
            if (c < M_valid) {
                float rc = rs[c], sg = rc * g_s2, su = rc * u_s2;
                float gl = ag[tb][sub_c] * sg, ul = au[tb][sub_c] * su;
                float gh = ag[tb][sub_c + 2] * sg, uh = au[tb][sub_c + 2] * su;
                float f0 = ((gl / (1.0f + __expf(-gl))) * ul) * inv_gs;
                float f1 = ((gh / (1.0f + __expf(-gh))) * uh) * inv_gs;
                float lm = fmaxf(fabsf(f0), fabsf(f1));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 16));
                s_byte = f32_to_ue4m3(lm * (1.0f / 6.0f));
                float sv = ue4m3_to_f32_dev(s_byte), inv_s = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
                float f0n = __shfl_down_sync(0xffffffffu, f0, 4), f1n = __shfl_down_sync(0xffffffffu, f1, 4);
                uint32_t p0 = ((g & 1) == 0) ? (uint32_t)f32x2_to_e2m1x2(f0 * inv_s, f0n * inv_s) : 0u;
                uint32_t p1 = ((g & 1) == 0) ? (uint32_t)f32x2_to_e2m1x2(f1 * inv_s, f1n * inv_s) : 0u;
                p0 |= (__shfl_down_sync(0xffffffffu, p0, 8) << 8); p1 |= (__shfl_down_sync(0xffffffffu, p1, 8) << 8);
                p0 |= (__shfl_down_sync(0xffffffffu, p0, 16) << 16); p1 |= (__shfl_down_sync(0xffffffffu, p1, 16) << 16);
                q_lo32 = p0; q_hi32 = p1;
            }
            if (g == 0) {
                uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(oxq + ((size_t)tb * I64 + o_kk) * 32 + g_q * 4);
                xq_u32[off_lo] = q_lo32; xq_u32[off_hi] = q_hi32;
                reinterpret_cast<uint8_t*>(oxs + ((size_t)tb * I64 + o_kk) * 8 + g_q)[o_tq] = s_byte;
            }
        }
    }
}

inline void launch_nvfp4_splitk4_auto(
    const Nvfp4Linear& w, float4 s2s, bool use_qkv,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* ws_partial, int M, int tok_blocks, cudaStream_t s)
{
    if (!w.w_rm) { launch_nvfp4_splitk4_noreduce(w, s2s, use_qkv, x_q, x_s, row_scales, ws_partial, M, tok_blocks, s); return; }
    constexpr int SK = 4; int n_tiles = w.N >> 4;
    if (use_qkv) {
        constexpr int WARPS = 4; dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_splitk_lt_smem128_kernel<1, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_splitk_lt_smem128_kernel<2, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_splitk_lt_smem128_kernel<4, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_splitk_lt_smem128_kernel<6, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_splitk_lt_smem128_kernel<8, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
    } else if (w.K > 8192) {
        constexpr int WARPS = 2; dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_splitk_lt_smem128_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_splitk_lt_smem128_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_splitk_lt_smem128_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_splitk_lt_smem128_kernel<6, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_splitk_lt_smem128_kernel<8, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    } else {
        constexpr int WARPS = 4; dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_splitk_lt_smem128_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_splitk_lt_smem128_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_splitk_lt_smem128_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_splitk_lt_smem128_kernel<6, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_splitk_lt_smem128_kernel<8, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.w_rm, w.w_sf, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    }
}

inline void launch_nvfp4_swiglu_quant_auto(
    const Nvfp4Linear& gu, float gate_s2, float up_s2, float out_static_scale,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    uint2* out_xq, uint32_t* out_xs, float* out_rs,
    int I_dim, int M, int tok_blocks, cudaStream_t s)
{
    if (!gu.w_rm) { launch_nvfp4_swiglu_quant(gu, gate_s2, up_s2, out_static_scale, x_q, x_s, row_scales, out_xq, out_xs, out_rs, I_dim, M, tok_blocks, s); return; }
    int grid = I_dim >> 4;
    if (tok_blocks == 1) nvfp4_swiglu_quant_lt_cpasync_kernel<1, 1, 4><<<grid, 32, 0, s>>>(gu.w_rm, gu.w_sf, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else if (tok_blocks == 2) nvfp4_swiglu_quant_lt_cpasync_kernel<2, 1, 4><<<grid, 32, 0, s>>>(gu.w_rm, gu.w_sf, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else if (tok_blocks == 4) nvfp4_swiglu_quant_lt_cpasync_kernel<4, 1, 4><<<grid, 32, 0, s>>>(gu.w_rm, gu.w_sf, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else if (tok_blocks == 6) nvfp4_swiglu_quant_lt_cpasync_kernel<6, 1, 4><<<grid, 32, 0, s>>>(gu.w_rm, gu.w_sf, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else nvfp4_swiglu_quant_lt_cpasync_kernel<8, 1, 4><<<grid, 32, 0, s>>>(gu.w_rm, gu.w_sf, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
}

// Fast FP8 E4M3 v2 Attention: __byte_perm 4x4 STS.32 transpose (max_diff=0.0000000) + double-buffering!
__device__ __forceinline__ void pf_transpose4x4_store_vt(
    uint8_t (&s_vt)[MG_HD][36], uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    int d_base, int k_base)
{
    uint32_t t0 = __byte_perm(v0, v1, 0x5140), t1 = __byte_perm(v2, v3, 0x5140);
    uint32_t t2 = __byte_perm(v0, v1, 0x7362), t3 = __byte_perm(v2, v3, 0x7362);
    *reinterpret_cast<uint32_t*>(&s_vt[d_base + 0][k_base]) = __byte_perm(t0, t1, 0x5410);
    *reinterpret_cast<uint32_t*>(&s_vt[d_base + 1][k_base]) = __byte_perm(t0, t1, 0x7632);
    *reinterpret_cast<uint32_t*>(&s_vt[d_base + 2][k_base]) = __byte_perm(t2, t3, 0x5410);
    *reinterpret_cast<uint32_t*>(&s_vt[d_base + 3][k_base]) = __byte_perm(t2, t3, 0x7632);
}

template <bool IS_SWA, int SPLITS>
__launch_bounds__(512)
__global__ void pf_attn_e4m3_v2_db_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const uint8_t* __restrict__ k_e4m3, const uint8_t* __restrict__ v_e4m3,
    const float* __restrict__ k_sc, const float* __restrict__ v_sc, const float* __restrict__ vs_max,
    const int* __restrict__ pos0_dev, float* __restrict__ split_ws,
    int M, int top_blk, int min_sparse_blk, int max_out_keys, int kv_base_off = 0)
{
    constexpr int TILE = 32, WARPS = 16;
    const int split_id = blockIdx.x, kh = blockIdx.y, m_tile = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q_idx = m_tile * WARPS + warp;
    const bool valid_q = (q_idx < M);
    const int qh_base = kh * 16;
    const int pos0 = *pos0_dev;
    int n_hist_keys = 0, end_keys = 0, p_q_rel = -1, p_lo_rel = 0;
    if constexpr (IS_SWA) {
        int lo_all = max(0, pos0 - (MG_SWA_WIN - 1)), hi_all = pos0 + M - 1, total_k = hi_all - lo_all + 1;
        int min_lo_t = max(0, pos0 + m_tile * WARPS - (MG_SWA_WIN - 1)) - lo_all;
        int max_hi_t = min(hi_all, pos0 + min(M - 1, m_tile * WARPS + WARPS - 1)) - lo_all;
        p_lo_rel = valid_q ? (max(0, pos0 + q_idx - (MG_SWA_WIN - 1)) - lo_all) : 0;
        p_q_rel  = valid_q ? (pos0 + q_idx - lo_all) : -1;
        int span = max_hi_t - min_lo_t + 1;
        int per = ((span + SPLITS - 1) / SPLITS + TILE - 1) & ~(TILE - 1);
        int sb = min_lo_t + split_id * per, se = min(min(total_k, max_hi_t + 1), sb + per);
        if (sb >= se) {
            if (valid_q && lane == 0) {
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float* op = split_ws + ((size_t)(q_idx * MG_QH + qh_base + r) * SPLITS + split_id) * MG_ATTN_STRIDE;
                    op[MG_HD] = -1e30f; op[MG_HD + 1] = 0.0f;
                }
            }
            return;
        }
        n_hist_keys = sb; end_keys = se;
    } else {
        (void)p_lo_rel;
        int vis_end = pos0 + M, n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
        bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
        int nb_hist = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : b_hist_end;
        int nb_tail = n_blocks - b_hist_end;
        n_hist_keys = nb_hist * PH_BLK;
        end_keys = min((nb_hist + nb_tail) * PH_BLK, n_hist_keys + ((pos0 + min(M - 1, m_tile * WARPS + WARPS - 1)) - b_hist_end * PH_BLK + 1));
        p_q_rel = valid_q ? (n_hist_keys + (pos0 + q_idx) - b_hist_end * PH_BLK) : -1;
    }
    __shared__ uint8_t s_k[2][TILE][MG_HD + 16];
    __shared__ uint8_t s_vt[2][MG_HD][36];
    __shared__ float   s_ks[2][TILE], s_vs[2][TILE];
    const float vs_max_h = vs_max[kh], p_mul = (vs_max_h > 0.0f) ? (448.0f / vs_max_h) : 0.0f;
    uint32_t qa[4][4]; float qsc0 = 1.0f, qsc1 = 1.0f;
    if (valid_q) {
        const __nv_bfloat16* qb = q_bf16 + (size_t)(q_idx * MG_QH + qh_base) * MG_HD;
        float qr0[32], qr1[32], am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k0 = ki * 32 + t * 4;
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
            float2 a0=__bfloat1622float2(__ldg(r0+0)), a1=__bfloat1622float2(__ldg(r0+1)), a2=__bfloat1622float2(__ldg(r0+8)), a3=__bfloat1622float2(__ldg(r0+9));
            float2 b0=__bfloat1622float2(__ldg(r1+0)), b1=__bfloat1622float2(__ldg(r1+1)), b2=__bfloat1622float2(__ldg(r1+8)), b3=__bfloat1622float2(__ldg(r1+9));
            qr0[ki*8+0]=a0.x; qr0[ki*8+1]=a0.y; qr0[ki*8+2]=a1.x; qr0[ki*8+3]=a1.y;
            qr0[ki*8+4]=a2.x; qr0[ki*8+5]=a2.y; qr0[ki*8+6]=a3.x; qr0[ki*8+7]=a3.y;
            qr1[ki*8+0]=b0.x; qr1[ki*8+1]=b0.y; qr1[ki*8+2]=b1.x; qr1[ki*8+3]=b1.y;
            qr1[ki*8+4]=b2.x; qr1[ki*8+5]=b2.y; qr1[ki*8+6]=b3.x; qr1[ki*8+7]=b3.y;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { am0 = fmaxf(am0, fabsf(qr0[ki*8+i])); am1 = fmaxf(am1, fabsf(qr1[ki*8+i])); }
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        qsc0 = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f; float iq0 = 1.0f / qsc0;
        qsc1 = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f; float iq1 = 1.0f / qsc1;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            qa[ki][0] = pf_pack_e4m3x4(qr0[ki*8+0]*iq0, qr0[ki*8+1]*iq0, qr0[ki*8+2]*iq0, qr0[ki*8+3]*iq0);
            qa[ki][1] = pf_pack_e4m3x4(qr1[ki*8+0]*iq1, qr1[ki*8+1]*iq1, qr1[ki*8+2]*iq1, qr1[ki*8+3]*iq1);
            qa[ki][2] = pf_pack_e4m3x4(qr0[ki*8+4]*iq0, qr0[ki*8+5]*iq0, qr0[ki*8+6]*iq0, qr0[ki*8+7]*iq0);
            qa[ki][3] = pf_pack_e4m3x4(qr1[ki*8+4]*iq1, qr1[ki*8+5]*iq1, qr1[ki*8+6]*iq1, qr1[ki*8+7]*iq1);
        }
    }
    const size_t h_off = (size_t)kh * max_out_keys + kv_base_off;
    const uint8_t* kb_head = k_e4m3 + h_off * MG_HD;
    const uint8_t* vb_head = v_e4m3 + h_off * MG_HD;
    const float* ksh = k_sc + h_off;
    const float* vsh = v_sc + h_off;
    float oa[16][4] = {}; float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;

    auto load_stage = [&](int st, int kb, int cnt) {
        if (tid < TILE) { s_ks[st][tid] = (tid < cnt) ? ksh[kb + tid] : 0.0f; s_vs[st][tid] = (tid < cnt) ? (vsh[kb + tid] * p_mul) : 0.0f; }
        if (tid < 256) {
            int kt = tid >> 3, c16 = (tid & 7) << 4;
            *reinterpret_cast<uint4*>(&s_k[st][kt][c16]) = (kt < cnt) ? *reinterpret_cast<const uint4*>(kb_head + (size_t)(kb + kt) * MG_HD + c16) : make_uint4(0,0,0,0);
        } else {
            int idx = tid - 256, k4 = (idx >> 5) << 2, d4 = (idx & 31) << 2;
            uint32_t v0 = (k4+0 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+0)*MG_HD + d4) : 0u;
            uint32_t v1 = (k4+1 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+1)*MG_HD + d4) : 0u;
            uint32_t v2 = (k4+2 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+2)*MG_HD + d4) : 0u;
            uint32_t v3 = (k4+3 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+3)*MG_HD + d4) : 0u;
            pf_transpose4x4_store_vt(s_vt[st], v0, v1, v2, v3, d4, k4);
        }
    };
    auto compute_stage = [&](int st, int tk_beg, int tk_end) {
        if (!valid_q || tk_beg >= tk_end) return;
        float sc[4][4] = {};
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k0 = ki * 32 + t * 4;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int key = ni * 8 + g;
                uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_k[st][key][k0]), *reinterpret_cast<const uint32_t*>(&s_k[st][key][k0 + 16]) };
                pf_mma_e4m3_m16n8k32(sc[ni], qa[ki], b);
            }
        }
        float rmax0 = m0, rmax1 = m1;
        bool full_tile = (tk_beg == 0 && tk_end == TILE);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
            float ks0 = s_ks[st][kc0], ks1 = s_ks[st][kc1];
            if (full_tile) {
                sc[ni][0] *= ks0 * qsc0; sc[ni][1] *= ks1 * qsc0; sc[ni][2] *= ks0 * qsc1; sc[ni][3] *= ks1 * qsc1;
            } else {
                bool v0 = (kc0 >= tk_beg && kc0 < tk_end), v1 = (kc1 >= tk_beg && kc1 < tk_end);
                sc[ni][0] = v0 ? (sc[ni][0] * ks0 * qsc0) : -1e30f; sc[ni][1] = v1 ? (sc[ni][1] * ks1 * qsc0) : -1e30f;
                sc[ni][2] = v0 ? (sc[ni][2] * ks0 * qsc1) : -1e30f; sc[ni][3] = v1 ? (sc[ni][3] * ks1 * qsc1) : -1e30f;
            }
            rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1])); rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1)); rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1)); rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
        float al0 = (l0 == 0.0f) ? 0.0f : __expf(m0 - rmax0), al1 = (l1 == 0.0f) ? 0.0f : __expf(m1 - rmax1);
        float sum0 = 0.0f, sum1 = 0.0f; uint16_t p0[4], p1[4]; uint32_t pa[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int kc0 = r * 8 + t * 2, kc1 = kc0 + 1;
            bool v0 = full_tile || (kc0 >= tk_beg && kc0 < tk_end), v1 = full_tile || (kc1 >= tk_beg && kc1 < tk_end);
            float w00 = v0 ? __expf(sc[r][0] - rmax0) : 0.0f, w01 = v1 ? __expf(sc[r][1] - rmax0) : 0.0f;
            float w10 = v0 ? __expf(sc[r][2] - rmax1) : 0.0f, w11 = v1 ? __expf(sc[r][3] - rmax1) : 0.0f;
            sum0 += w00 + w01; sum1 += w10 + w11;
            float vs0 = s_vs[st][kc0], vs1 = s_vs[st][kc1];
            p0[r] = pf_pack_e4m3x2(w00 * vs0, w01 * vs1); p1[r] = pf_pack_e4m3x2(w10 * vs0, w11 * vs1);
        }
        pf_pack_p_to_a_m16n8k32(p0, p1, g, t, pa);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = fmaf(l0, al0, sum0); m0 = rmax0; l1 = fmaf(l1, al1, sum1); m1 = rmax1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            oa[ni][0] *= al0; oa[ni][1] *= al0; oa[ni][2] *= al1; oa[ni][3] *= al1;
            int dim = ni * 8 + g;
            uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[st][dim][t*4]), *reinterpret_cast<const uint32_t*>(&s_vt[st][dim][t*4 + 16]) };
            pf_mma_e4m3_m16n8k32(oa[ni], pa, b);
        }
    };
    if constexpr (IS_SWA) {
        if (n_hist_keys < end_keys) {
            load_stage(0, n_hist_keys, min(TILE, end_keys - n_hist_keys));
            __syncthreads();
            for (int it = 0, kb = n_hist_keys; kb < end_keys; ++it, kb += TILE) {
                int cur = it & 1, nxt = cur ^ 1, nkb = kb + TILE;
                if (nkb < end_keys) load_stage(nxt, nkb, min(TILE, end_keys - nkb));
                int cnt = min(TILE, end_keys - kb);
                compute_stage(cur, max(0, p_lo_rel - kb), min(cnt, p_q_rel - kb + 1));
                __syncthreads();
            }
        }
    } else {
        int n_tiles_hist = (n_hist_keys + TILE - 1) / TILE;
        if (split_id < n_tiles_hist) {
            load_stage(0, split_id * TILE, min(TILE, n_hist_keys - split_id * TILE));
            __syncthreads();
            for (int it = 0, ti = split_id; ti < n_tiles_hist; ++it, ti += SPLITS) {
                int cur = it & 1, nxt = cur ^ 1, nti = ti + SPLITS;
                if (nti < n_tiles_hist) { int nkb = nti * TILE; load_stage(nxt, nkb, min(TILE, n_hist_keys - nkb)); }
                compute_stage(cur, 0, min(TILE, n_hist_keys - ti * TILE));
                __syncthreads();
            }
        }
        if (split_id == SPLITS - 1) {
            for (int kb = n_hist_keys; kb < end_keys; kb += TILE) {
                int cnt = min(TILE, end_keys - kb);
                load_stage(0, kb, cnt); __syncthreads();
                compute_stage(0, 0, (kb <= p_q_rel) ? min(cnt, p_q_rel - kb + 1) : 0);
                __syncthreads();
            }
        }
    }
    if (valid_q) {
        float unscale = vs_max_h * (1.0f / 448.0f);
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int d0 = ni * 8 + t * 2;
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[d0] = oa[ni][0] * unscale; op0[d0 + 1] = oa[ni][1] * unscale;
            op1[d0] = oa[ni][2] * unscale; op1[d0 + 1] = oa[ni][3] * unscale;
        }
        if (t == 0) {
            float* op0 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g) * SPLITS + split_id) * MG_ATTN_STRIDE;
            float* op1 = split_ws + ((size_t)(q_idx * MG_QH + qh_base + g + 8) * SPLITS + split_id) * MG_ATTN_STRIDE;
            op0[MG_HD] = m0; op0[MG_HD + 1] = l0; op1[MG_HD] = m1; op1[MG_HD + 1] = l1;
        }
    }
}

// 100%-causal one-shot SWA helpers for M=2048 prefill (zero ring-buffer overwrite & zero redundant BF16 read!)
__global__ void pf_quant_swa_e4m3_hist_kernel(
    const __nv_bfloat16* __restrict__ k_ring, const __nv_bfloat16* __restrict__ v_ring,
    const int* __restrict__ pos0_dev,
    uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v,
    float* __restrict__ out_ks, float* __restrict__ out_vs, float* __restrict__ vs_max,
    int max_out_keys)
{
    const int pos0 = *pos0_dev;
    if (pos0 <= 0) return;
    const int bi = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x;
    const int key_in_blk = tid >> 4, sub = tid & 15, d0 = sub * 8;
    const int lo_all = max(0, pos0 - (MG_SWA_WIN - 1)), hi_hist = pos0 - 1;
    const int dst_key = bi * 16 + key_in_blk, p = lo_all + dst_key;
    if (dst_key >= max_out_keys || p > hi_hist) return;
    int slot = p & MG_SWA_MASK;
    uint4 kv = *reinterpret_cast<const uint4*>(k_ring + (size_t)slot * MG_KVDIM + kh * MG_HD + d0);
    uint4 vv = *reinterpret_cast<const uint4*>(v_ring + (size_t)slot * MG_KVDIM + kh * MG_HD + d0);
    const __nv_bfloat162* kp2 = reinterpret_cast<const __nv_bfloat162*>(&kv);
    const __nv_bfloat162* vp2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
    float kf[8], vf[8], kam = 0.0f, vam = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f=__bfloat1622float2(kp2[i]); kf[i*2]=f.x; kf[i*2+1]=f.y; kam=fmaxf(kam,fmaxf(fabsf(f.x),fabsf(f.y)));
        float2 g=__bfloat1622float2(vp2[i]); vf[i*2]=g.x; vf[i*2+1]=g.y; vam=fmaxf(vam,fmaxf(fabsf(g.x),fabsf(g.y)));
    }
    #pragma unroll
    for (int s = 8; s > 0; s >>= 1) { kam=fmaxf(kam,__shfl_xor_sync(0xffffffffu,kam,s)); vam=fmaxf(vam,__shfl_xor_sync(0xffffffffu,vam,s)); }
    float ks = (kam > 0.0f) ? (kam / 448.0f) : 1.0f, iks = 1.0f / ks;
    float vs = (vam > 0.0f) ? (vam / 448.0f) : 1.0f, ivs = 1.0f / vs;
    uint8_t* kd = out_k + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    uint8_t* vd = out_v + ((size_t)kh * max_out_keys + dst_key) * MG_HD + d0;
    *reinterpret_cast<uint2*>(kd) = make_uint2(pf_pack_e4m3x4(kf[0]*iks,kf[1]*iks,kf[2]*iks,kf[3]*iks), pf_pack_e4m3x4(kf[4]*iks,kf[5]*iks,kf[6]*iks,kf[7]*iks));
    *reinterpret_cast<uint2*>(vd) = make_uint2(pf_pack_e4m3x4(vf[0]*ivs,vf[1]*ivs,vf[2]*ivs,vf[3]*ivs), pf_pack_e4m3x4(vf[4]*ivs,vf[5]*ivs,vf[6]*ivs,vf[7]*ivs));
    if (sub == 0) {
        out_ks[(size_t)kh*max_out_keys+dst_key] = ks * MG_ATTN_SCALE;
        out_vs[(size_t)kh*max_out_keys+dst_key] = vs;
        if (vs > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(&vs_max[kh]), __float_as_uint(vs));
    }
}

__global__ void pf_qk_norm_rope_write_swa_bf16_e4m3_kernel(
    const __nv_bfloat16* __restrict__ qkvg_bf16, const float* __restrict__ in_rs, float4 qs2,
    const int* __restrict__ pos0_dev,
    __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_ring, __nv_bfloat16* __restrict__ v_ring,
    uint8_t* __restrict__ out_k, uint8_t* __restrict__ out_v,
    float* __restrict__ out_ks, float* __restrict__ out_vs, float* __restrict__ vs_max,
    int M, int max_out_keys, int n_valid)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos0 = *pos0_dev, pos = pos0 + t;
    const int lo_all = max(0, pos0 - (MG_SWA_WIN - 1)), dst_key = pos - lo_all;
    const float rt = in_rs[t];
    const __nv_bfloat16* row = qkvg_bf16 + (size_t)t * MG_QKVG_DIM;
    __shared__ float ws[2];
    if (h >= 34) {
        int vh = h - 34; size_t base = MG_QDIM + MG_KVDIM + vh * MG_HD;
        float sc = rt * qs2.z;
        float v0 = __bfloat162float(row[base + i]) * sc;
        float v1 = __bfloat162float(row[base + i + 64]) * sc;
        __nv_bfloat16* vd = v_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + vh * MG_HD;
        if (t < n_valid) { vd[i] = __float2bfloat16(v0); vd[i + 64] = __float2bfloat16(v1); }
        float am = warp_max_f32(fmaxf(fabsf(v0), fabsf(v1)));
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float vs = fmaxf(ws[0], ws[1]) * (1.0f / 448.0f);
        float ivs = (vs > 0.0f) ? (1.0f / vs) : 0.0f;
        uint8_t* ov = out_v + ((size_t)vh * max_out_keys + dst_key) * MG_HD;
        ov[i] = (uint8_t)__nv_cvt_float_to_fp8(v0 * ivs, __NV_SATFINITE, __NV_E4M3);
        ov[i + 64] = (uint8_t)__nv_cvt_float_to_fp8(v1 * ivs, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) {
            out_vs[(size_t)vh * max_out_keys + dst_key] = vs;
            if (vs > 0.0f) atomicMax(reinterpret_cast<unsigned int*>(&vs_max[vh]), __float_as_uint(vs));
        }
        return;
    }
    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * MG_HD) : (size_t)(MG_QDIM + (h - 32) * MG_HD);
    float sc = rt * (is_q ? qs2.x : qs2.y);
    float x0 = __bfloat162float(row[base + i]) * sc;
    float x1 = __bfloat162float(row[base + i + 64]) * sc;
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
        int kh = h - 32;
        __nv_bfloat16* kd = k_ring + (size_t)(pos & MG_SWA_MASK) * MG_KVDIM + kh * MG_HD;
        if (t < n_valid) { kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1); }
        float am = warp_max_f32(fmaxf(fabsf(r0), fabsf(r1)));
        __syncthreads();
        if ((i & 31) == 0) ws[i >> 5] = am;
        __syncthreads();
        float ks = fmaxf(ws[0], ws[1]) * (1.0f / 448.0f);
        float iks = (ks > 0.0f) ? (1.0f / ks) : 0.0f;
        uint8_t* ok = out_k + ((size_t)kh * max_out_keys + dst_key) * MG_HD;
        ok[i] = (uint8_t)__nv_cvt_float_to_fp8(r0 * iks, __NV_SATFINITE, __NV_E4M3);
        ok[i + 64] = (uint8_t)__nv_cvt_float_to_fp8(r1 * iks, __NV_SATFINITE, __NV_E4M3);
        if (i == 0) out_ks[(size_t)kh * max_out_keys + dst_key] = ks * MG_ATTN_SCALE;
    }
}

__device__ __forceinline__ float pf_fast_ex2(float x) {
    float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
}

// ============================================================================
// v6 Ultra-Fast Kernels:
// - Fused 1-shot FP8 E4M3 Attention (SWA + PHOTON M=2048, SPLITS=1, skip-rescale,
//   ex2.approx.ftz.f32, zero-smem in-warp FWHT-128, direct BF16 ao write!)
// - BF16 residual stream (cuts rn + po HBM traffic in HALF: 8.17 -> ~4.5 ms!)
// - BF16 ao activation quantizer (cuts qa read traffic in HALF!)
// ============================================================================
template <bool IS_SWA, int TILE, int WARPS, bool ROTATE_OUT>
__launch_bounds__(WARPS * 32)
__global__ void pf_attn_e4m3_v6_fused_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    const uint8_t* __restrict__ k_e4m3, const uint8_t* __restrict__ v_e4m3,
    const float* __restrict__ k_sc, const float* __restrict__ v_sc, const float* __restrict__ vs_max,
    const int* __restrict__ pos0_dev,
    const __nv_bfloat16* __restrict__ qkvg_bf16, const float* __restrict__ in_rs, float gate_s2,
    __nv_bfloat16* __restrict__ ao_bf16_out,
    int M, int top_blk, int min_sparse_blk, int max_out_keys)
{
    const int kh = blockIdx.y, m_tile = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int q_idx = m_tile * WARPS + warp;
    const bool valid_q = (q_idx < M);
    const int qh_base = kh * 16;
    const int pos0 = *pos0_dev;
    int n_hist_keys = 0, end_keys = 0, p_q_rel = -1, p_lo_rel = 0;
    if constexpr (IS_SWA) {
        int lo_all = max(0, pos0 - (MG_SWA_WIN - 1)), hi_all = pos0 + M - 1, total_k = hi_all - lo_all + 1;
        n_hist_keys = max(0, pos0 + m_tile * WARPS - (MG_SWA_WIN - 1)) - lo_all;
        end_keys = min(total_k, min(hi_all, pos0 + min(M - 1, m_tile * WARPS + WARPS - 1)) - lo_all + 1);
        p_lo_rel = valid_q ? (max(0, pos0 + q_idx - (MG_SWA_WIN - 1)) - lo_all) : 0;
        p_q_rel  = valid_q ? (pos0 + q_idx - lo_all) : -1;
    } else {
        (void)p_lo_rel;
        int vis_end = pos0 + M, n_blocks = (vis_end + PH_BLK - 1) / PH_BLK, b_hist_end = pos0 / PH_BLK;
        bool sparse = (top_blk > 0) && (b_hist_end > min_sparse_blk) && (b_hist_end > PH_SINK_BLK + PH_RECENT_BLK + top_blk);
        int nb_hist = sparse ? (PH_SINK_BLK + top_blk + PH_RECENT_BLK) : b_hist_end;
        int nb_tail = n_blocks - b_hist_end;
        n_hist_keys = nb_hist * PH_BLK;
        end_keys = min((nb_hist + nb_tail) * PH_BLK, n_hist_keys + ((pos0 + min(M - 1, m_tile * WARPS + WARPS - 1)) - b_hist_end * PH_BLK + 1));
        p_q_rel = valid_q ? (n_hist_keys + (pos0 + q_idx) - b_hist_end * PH_BLK) : -1;
    }
    __shared__ uint8_t s_k[2][TILE][MG_HD + 16];
    __shared__ uint8_t s_vt[2][MG_HD][TILE + 4];
    __shared__ float   s_ks[2][TILE], s_vs[2][TILE];
    const float vs_max_h = vs_max[kh], p_mul = (vs_max_h > 0.0f) ? (448.0f / vs_max_h) : 0.0f;
    static constexpr float LOG2E = 1.4426950408889634f;
    uint32_t qa[4][4]; float qsc0_l2 = LOG2E, qsc1_l2 = LOG2E;
    if (valid_q) {
        const __nv_bfloat16* qb = q_bf16 + (size_t)(q_idx * MG_QH + qh_base) * MG_HD;
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k0 = ki * 32 + t * 4;
            const uint2* r0 = reinterpret_cast<const uint2*>(qb + (g + 0) * MG_HD + k0);
            const uint2* r1 = reinterpret_cast<const uint2*>(qb + (g + 8) * MG_HD + k0);
            uint2 u0 = __ldg(r0+0), u1 = __ldg(r0+4), v0 = __ldg(r1+0), v1 = __ldg(r1+4);
            const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u1);
            const __nv_bfloat162* c = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* d = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float2 f0=__bfloat1622float2(a[i]), f1=__bfloat1622float2(b[i]);
                float2 g0=__bfloat1622float2(c[i]), g1=__bfloat1622float2(d[i]);
                am0 = fmaxf(am0, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
                am1 = fmaxf(am1, fmaxf(fmaxf(fabsf(g0.x), fabsf(g0.y)), fmaxf(fabsf(g1.x), fabsf(g1.y))));
            }
        }
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1)); am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1)); am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        float qsc0 = (am0 > 0.0f) ? (am0 / 448.0f) : 1.0f, iq0 = 1.0f / qsc0;
        float qsc1 = (am1 > 0.0f) ? (am1 / 448.0f) : 1.0f, iq1 = 1.0f / qsc1;
        qsc0_l2 = qsc0 * LOG2E; qsc1_l2 = qsc1 * LOG2E;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k0 = ki * 32 + t * 4;
            const uint2* r0 = reinterpret_cast<const uint2*>(qb + (g + 0) * MG_HD + k0);
            const uint2* r1 = reinterpret_cast<const uint2*>(qb + (g + 8) * MG_HD + k0);
            uint2 u0 = __ldg(r0+0), u1 = __ldg(r0+4), v0 = __ldg(r1+0), v1 = __ldg(r1+4);
            const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&u0);
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u1);
            const __nv_bfloat162* c = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const __nv_bfloat162* d = reinterpret_cast<const __nv_bfloat162*>(&v1);
            float2 a0=__bfloat1622float2(a[0]), a1=__bfloat1622float2(a[1]);
            float2 b0=__bfloat1622float2(b[0]), b1=__bfloat1622float2(b[1]);
            float2 c0=__bfloat1622float2(c[0]), c1=__bfloat1622float2(c[1]);
            float2 d0=__bfloat1622float2(d[0]), d1=__bfloat1622float2(d[1]);
            qa[ki][0] = pf_pack_e4m3x4(a0.x*iq0, a0.y*iq0, a1.x*iq0, a1.y*iq0);
            qa[ki][1] = pf_pack_e4m3x4(c0.x*iq1, c0.y*iq1, c1.x*iq1, c1.y*iq1);
            qa[ki][2] = pf_pack_e4m3x4(b0.x*iq0, b0.y*iq0, b1.x*iq0, b1.y*iq0);
            qa[ki][3] = pf_pack_e4m3x4(d0.x*iq1, d0.y*iq1, d1.x*iq1, d1.y*iq1);
        }
    }
    const size_t h_off = (size_t)kh * max_out_keys;
    const uint8_t* kb_head = k_e4m3 + h_off * MG_HD;
    const uint8_t* vb_head = v_e4m3 + h_off * MG_HD;
    const float* ksh = k_sc + h_off;
    const float* vsh = v_sc + h_off;
    float oa[16][4] = {}; float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    constexpr int NT = WARPS * 32;

    auto load_stage = [&](int st, int kb, int cnt) {
        if (tid < TILE) { s_ks[st][tid] = (tid < cnt) ? ksh[kb + tid] : 0.0f; s_vs[st][tid] = (tid < cnt) ? (vsh[kb + tid] * p_mul) : 0.0f; }
        for (int idx = tid; idx < TILE * 8; idx += NT) {
            int kt = idx >> 3, c16 = (idx & 7) << 4;
            *reinterpret_cast<uint4*>(&s_k[st][kt][c16]) = (kt < cnt) ? *reinterpret_cast<const uint4*>(kb_head + (size_t)(kb + kt) * MG_HD + c16) : make_uint4(0,0,0,0);
        }
        for (int idx = tid; idx < (TILE / 4) * 32; idx += NT) {
            int k4 = (idx >> 5) << 2, d4 = (idx & 31) << 2;
            uint32_t v0 = (k4+0 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+0)*MG_HD + d4) : 0u;
            uint32_t v1 = (k4+1 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+1)*MG_HD + d4) : 0u;
            uint32_t v2 = (k4+2 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+2)*MG_HD + d4) : 0u;
            uint32_t v3 = (k4+3 < cnt) ? *reinterpret_cast<const uint32_t*>(vb_head + (size_t)(kb+k4+3)*MG_HD + d4) : 0u;
            pf_transpose4x4_store_vt(s_vt[st], v0, v1, v2, v3, d4, k4);
        }
    };
    auto compute_stage = [&](int st, int tk_beg, int tk_end) {
        if (!valid_q || tk_beg >= tk_end) return;
        float sc[4][4] = {};
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k0 = ki * 32 + t * 4;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int key = ni * 8 + g;
                uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_k[st][key][k0]), *reinterpret_cast<const uint32_t*>(&s_k[st][key][k0 + 16]) };
                pf_mma_e4m3_m16n8k32(sc[ni], qa[ki], b);
            }
        }
        float rmax0 = m0, rmax1 = m1;
        bool full_tile = (tk_beg == 0 && tk_end == TILE);
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
            float ks0 = s_ks[st][kc0], ks1 = s_ks[st][kc1];
            if (full_tile) {
                sc[ni][0] *= ks0 * qsc0_l2; sc[ni][1] *= ks1 * qsc0_l2;
                sc[ni][2] *= ks0 * qsc1_l2; sc[ni][3] *= ks1 * qsc1_l2;
            } else {
                bool v0 = (kc0 >= tk_beg && kc0 < tk_end), v1 = (kc1 >= tk_beg && kc1 < tk_end);
                sc[ni][0] = v0 ? (sc[ni][0] * ks0 * qsc0_l2) : -1e30f; sc[ni][1] = v1 ? (sc[ni][1] * ks1 * qsc0_l2) : -1e30f;
                sc[ni][2] = v0 ? (sc[ni][2] * ks0 * qsc1_l2) : -1e30f; sc[ni][3] = v1 ? (sc[ni][3] * ks1 * qsc1_l2) : -1e30f;
            }
            rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1])); rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
        }
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1)); rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1)); rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
        float al0 = (l0 == 0.0f) ? 0.0f : pf_fast_ex2(m0 - rmax0), al1 = (l1 == 0.0f) ? 0.0f : pf_fast_ex2(m1 - rmax1);
        if (!__all_sync(0xffffffffu, (rmax0 == m0 && rmax1 == m1 && l0 > 0.0f && l1 > 0.0f))) {
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) { oa[ni][0] *= al0; oa[ni][1] *= al0; oa[ni][2] *= al1; oa[ni][3] *= al1; }
        }
        float sum0 = 0.0f, sum1 = 0.0f; uint16_t p0[4], p1[4]; uint32_t pa[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int kc0 = r * 8 + t * 2, kc1 = kc0 + 1;
            bool v0 = full_tile || (kc0 >= tk_beg && kc0 < tk_end), v1 = full_tile || (kc1 >= tk_beg && kc1 < tk_end);
            float w00 = v0 ? pf_fast_ex2(sc[r][0] - rmax0) : 0.0f, w01 = v1 ? pf_fast_ex2(sc[r][1] - rmax0) : 0.0f;
            float w10 = v0 ? pf_fast_ex2(sc[r][2] - rmax1) : 0.0f, w11 = v1 ? pf_fast_ex2(sc[r][3] - rmax1) : 0.0f;
            sum0 += w00 + w01; sum1 += w10 + w11;
            float vs0 = s_vs[st][kc0], vs1 = s_vs[st][kc1];
            p0[r] = pf_pack_e4m3x2(w00 * vs0, w01 * vs1); p1[r] = pf_pack_e4m3x2(w10 * vs0, w11 * vs1);
        }
        pf_pack_p_to_a_m16n8k32(p0, p1, g, t, pa);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1); sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1); sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = fmaf(l0, al0, sum0); m0 = rmax0; l1 = fmaf(l1, al1, sum1); m1 = rmax1;
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            int dim = ni * 8 + g;
            uint32_t b[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[st][dim][t*4]), *reinterpret_cast<const uint32_t*>(&s_vt[st][dim][t*4 + 16]) };
            pf_mma_e4m3_m16n8k32(oa[ni], pa, b);
        }
    };

    int beg_all = IS_SWA ? n_hist_keys : 0;
    if (beg_all < end_keys) {
        load_stage(0, beg_all, min(TILE, end_keys - beg_all));
        __syncthreads();
        for (int it = 0, kb = beg_all; kb < end_keys; ++it, kb += TILE) {
            int cur = it & 1, nxt = cur ^ 1, nkb = kb + TILE;
            if (nkb < end_keys) load_stage(nxt, nkb, min(TILE, end_keys - nkb));
            int cnt = min(TILE, end_keys - kb);
            if constexpr (IS_SWA) compute_stage(cur, max(0, p_lo_rel - kb), min(cnt, p_q_rel - kb + 1));
            else if (kb < n_hist_keys) compute_stage(cur, 0, min(TILE, n_hist_keys - kb));
            else compute_stage(cur, 0, (kb <= p_q_rel) ? min(cnt, p_q_rel - kb + 1) : 0);
            __syncthreads();
        }
    }
    if (!valid_q) return;
    float inv0 = (l0 > 0.0f) ? (vs_max_h * (1.0f / 448.0f) / l0) : 0.0f;
    float inv1 = (l1 > 0.0f) ? (vs_max_h * (1.0f / 448.0f) / l1) : 0.0f;
    if constexpr (ROTATE_OUT) {
        // Exact zero-SMEM in-register + 4-lane-shfl FWHT-128 inverse rotation == PhVec128::rotate(true)!
        #pragma unroll
        for (int ni = 0; ni < 16; ++ni) {
            float a0 = oa[ni][0], b0 = oa[ni][1]; oa[ni][0] = a0 + b0; oa[ni][1] = a0 - b0;
            float a1 = oa[ni][2], b1 = oa[ni][3]; oa[ni][2] = a1 + b1; oa[ni][3] = a1 - b1;
        }
        #pragma unroll
        for (int sh = 1; sh <= 2; sh <<= 1) {
            float sgn = (t & sh) ? -1.0f : 1.0f;
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float v = oa[ni][c];
                    oa[ni][c] = __shfl_xor_sync(0xffffffffu, v, sh) + sgn * v;
                }
            }
        }
        #pragma unroll
        for (int st = 1; st < 16; st <<= 1) {
            #pragma unroll
            for (int ni = 0; ni < 16; ++ni) {
                if (!(ni & st)) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float a = oa[ni][c], b = oa[ni + st][c];
                        oa[ni][c] = a + b; oa[ni + st][c] = a - b;
                    }
                }
            }
        }
        inv0 *= PH_NORM_128; inv1 *= PH_NORM_128;
    }
    float gsc = in_rs[q_idx] * gate_s2;
    const __nv_bfloat16* gb0 = qkvg_bf16 + (size_t)q_idx * MG_QKVG_DIM + (MG_QDIM + 2 * MG_KVDIM) + (qh_base + g) * MG_HD;
    const __nv_bfloat16* gb1 = gb0 + 8 * MG_HD;
    __nv_bfloat16* op0 = ao_bf16_out + (size_t)q_idx * MG_QDIM + (qh_base + g) * MG_HD;
    __nv_bfloat16* op1 = op0 + 8 * MG_HD;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        int d0 = ni * 8 + t * 2;
        float s0 = ROTATE_OUT ? ph_rademacher_sign(d0)     : 1.0f;
        float s1 = ROTATE_OUT ? ph_rademacher_sign(d0 + 1) : 1.0f;
        float2 fg0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb0 + d0));
        float2 fg1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gb1 + d0));
        *reinterpret_cast<__nv_bfloat162*>(op0 + d0) = __floats2bfloat162_rn(
            (oa[ni][0] * inv0 * s0) / (1.0f + __expf(-(fg0.x * gsc))),
            (oa[ni][1] * inv0 * s1) / (1.0f + __expf(-(fg0.y * gsc))));
        *reinterpret_cast<__nv_bfloat162*>(op1 + d0) = __floats2bfloat162_rn(
            (oa[ni][2] * inv1 * s0) / (1.0f + __expf(-(fg1.x * gsc))),
            (oa[ni][3] * inv1 * s1) / (1.0f + __expf(-(fg1.y * gsc))));
    }
}

__launch_bounds__(512)
__global__ void pf_quant_act_bf16_lt_kernel(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ lt_b, uint8_t* __restrict__ lt_bs,
    float* __restrict__ row_scales, int M, int D)
{
    constexpr int THREADS = 512, NW = 16, ITERS = 2; // D=4096 -> D4=1024 exact!
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    __shared__ float sm_mx[NW], s_inv_gs;
    const uint2* x4 = reinterpret_cast<const uint2*>(x + (size_t)row * D);
    float4 sv[ITERS]; float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        uint2 pk = x4[tid + j * THREADS];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        sv[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) sm_mx[tid >> 5] = amax;
    __syncthreads();
    float mt = ((tid & 31) < NW) ? sm_mx[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
    mt = __shfl_sync(0xffffffffu, mt, 0);
    if (tid == 0) {
        float gs = (mt > 0.0f) ? (mt / (6.0f * 448.0f)) : 1.0f;
        s_inv_gs = 1.0f / gs;
        row_scales[row] = (mt > 0.0f) ? gs : 0.0f;
    }
    __syncthreads();
    float inv_gs = s_inv_gs;
    int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 fv = make_float4(sv[j].x * inv_gs, sv[j].y * inv_gs, sv[j].z * inv_gs, sv[j].w * inv_gs);
            pf_store_lt_act_16(fv, row, i >> 2, sub4, D, lt_b, lt_bs);
        }
    }
}

__global__ void pf_embed_nvfp4_lookup_bf16_kernel(
    const int* __restrict__ tok_ids, const uint8_t* __restrict__ emb_q, const uint8_t* __restrict__ emb_s,
    float emb_scale_2, __nv_bfloat16* __restrict__ out, int H, float norm_eps,
    const float* __restrict__ abl_b, float abl_s)
{
    const int m = blockIdx.x, tid = threadIdx.x, id = tok_ids[m];
    const uint8_t* rq = emb_q + (size_t)id * (H >> 1);
    const uint8_t* rs = emb_s + (size_t)id * (H >> 4);
    __nv_bfloat16* dst = out + (size_t)m * H;
    __shared__ float smem_dot[8], smem_sq[8];
    float sq = 0.0f, dot_b = 0.0f;
    for (int i = tid; i < (H >> 1); i += 256) {
        float2 fv = e2m1x2_to_f32x2_dev(rq[i]);
        float s = ue4m3_to_f32_dev(rs[i >> 3]) * emb_scale_2;
        float v0 = fv.x * s, v1 = fv.y * s;
        if (abl_b) dot_b += v0 * __ldg(abl_b + i * 2) + v1 * __ldg(abl_b + i * 2 + 1);
        else       sq += v0 * v0 + v1 * v1;
    }
    float coef = abl_b ? (block_sum_256(dot_b, smem_dot) * abl_s) : 0.0f;
    if (abl_b) {
        sq = 0.0f;
        for (int i = tid; i < (H >> 1); i += 256) {
            float2 fv = e2m1x2_to_f32x2_dev(rq[i]);
            float s = ue4m3_to_f32_dev(rs[i >> 3]) * emb_scale_2;
            float v0 = fv.x * s - coef * __ldg(abl_b + i * 2);
            float v1 = fv.y * s - coef * __ldg(abl_b + i * 2 + 1);
            sq += v0 * v0 + v1 * v1;
        }
    }
    float rstd = rsqrtf(block_sum_256(sq, smem_sq) / (float)H + norm_eps);
    for (int i = tid; i < (H >> 1); i += 256) {
        float2 fv = e2m1x2_to_f32x2_dev(rq[i]);
        float s = ue4m3_to_f32_dev(rs[i >> 3]) * emb_scale_2;
        float v0 = (abl_b ? (fv.x * s - coef * __ldg(abl_b + i * 2))     : (fv.x * s)) * rstd;
        float v1 = (abl_b ? (fv.y * s - coef * __ldg(abl_b + i * 2 + 1)) : (fv.y * s)) * rstd;
        *reinterpret_cast<__nv_bfloat162*>(dst + i * 2) = __floats2bfloat162_rn(v0, v1);
    }
}

__launch_bounds__(512)
__global__ void pf_rmsnorm_quant_bf16_res_lt_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    uint8_t* __restrict__ lt_b, uint8_t* __restrict__ lt_bs, float* __restrict__ row_scales,
    int M, int D, float eps)
{
    constexpr int THREADS = 512, NW = 16, ITERS = 4;
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    __shared__ float sm_sq[NW], sm_mx[NW], s_inv_gs;
    const uint2* x4 = reinterpret_cast<const uint2*>(x + (size_t)row * D);
    float4 sv[ITERS]; float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            uint2 pk = x4[i]; const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
            float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
            sv[j] = make_float4(f0.x, f0.y, f1.x, f1.y);
            sq += f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y;
        }
    }
    sq = warp_sum_f32(sq);
    if ((tid & 31) == 0) sm_sq[tid >> 5] = sq;
    __syncthreads();
    float tot = ((tid & 31) < NW) ? sm_sq[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    float rstd = rsqrtf(__shfl_sync(0xffffffffu, tot, 0) / (float)D + eps);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd * (1.0f + __bfloat162float(__ldg(w + k + 0))),
                sv[j].y * rstd * (1.0f + __bfloat162float(__ldg(w + k + 1))),
                sv[j].z * rstd * (1.0f + __bfloat162float(__ldg(w + k + 2))),
                sv[j].w * rstd * (1.0f + __bfloat162float(__ldg(w + k + 3))));
            sv[j] = nv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    amax = warp_max_f32(amax);
    if ((tid & 31) == 0) sm_mx[tid >> 5] = amax;
    __syncthreads();
    float mt = ((tid & 31) < NW) ? sm_mx[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
    mt = __shfl_sync(0xffffffffu, mt, 0);
    if (tid == 0) { float gs = (mt > 0.0f) ? (mt / (6.0f * 448.0f)) : 1.0f; s_inv_gs = 1.0f / gs; row_scales[row] = (mt > 0.0f) ? gs : 0.0f; }
    __syncthreads();
    float inv_gs = s_inv_gs; int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) pf_store_lt_act_16(make_float4(sv[j].x*inv_gs, sv[j].y*inv_gs, sv[j].z*inv_gs, sv[j].w*inv_gs), row, i >> 2, sub4, D, lt_b, lt_bs);
    }
}

template <bool STATIC_SCALE>
__launch_bounds__(1024)
__global__ void pf_post_norm_add_prenorm_quant_bf16_res_lt_kernel(
    const __nv_bfloat16* __restrict__ mat_bf16, const float* __restrict__ in_rs, float w_s2,
    const __nv_bfloat16* __restrict__ post_w, const __nv_bfloat16* __restrict__ pre_w,
    __nv_bfloat16* __restrict__ residual, uint8_t* __restrict__ lt_b, uint8_t* __restrict__ lt_bs,
    float* __restrict__ out_rs, float static_scale, int M, int D, float post_eps, float pre_eps,
    const float* __restrict__ abl_b, float abl_s, float abl_inv_norm)
{
    constexpr int THREADS = 1024, NW = 32, ITERS = 2;
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    const float msc = in_rs[row] * w_s2;
    const uint2* p4 = reinterpret_cast<const uint2*>(mat_bf16 + (size_t)row * D);
    uint2* rr4 = reinterpret_cast<uint2*>(residual + (size_t)row * D);
    __shared__ float sm_sq1[NW], sm_dot[NW], sm_sq2[NW], sm_mx[NW], s_inv_gs;
    auto bsum = [&](float v, float* sm) {
        v = warp_sum_f32(v); int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) sm[wp] = v; __syncthreads();
        float tot = sm[ln];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        return __shfl_sync(0xffffffffu, tot, 0);
    };
    float4 sv[ITERS], bv[ITERS]; uint2 pv_pk[ITERS];
    float sq1 = 0.0f, dot_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            uint2 pk = p4[i]; const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
            float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
            float4 s = make_float4(f0.x * msc, f0.y * msc, f1.x * msc, f1.y * msc);
            sv[j] = s; sq1 += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
            if (abl_b) {
                float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
                if (abl_inv_norm > 0.0f) {
                    uint2 rpw = __ldg(reinterpret_cast<const uint2*>(post_w) + i); pv_pk[j] = rpw;
                    const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&rpw);
                    b = make_float4(b.x*(1.0f+__bfloat162float(pw4[0])), b.y*(1.0f+__bfloat162float(pw4[1])),
                                    b.z*(1.0f+__bfloat162float(pw4[2])), b.w*(1.0f+__bfloat162float(pw4[3])));
                }
                bv[j] = b; dot_b += s.x*b.x + s.y*b.y + s.z*b.z + s.w*b.w;
            }
        }
    }
    float rstd1, coef = 0.0f;
    if (abl_b) {
        float sq_w = warp_sum_f32(sq1), dt_w = warp_sum_f32(dot_b); int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) { sm_sq1[wp] = sq_w; sm_dot[wp] = dt_w; } __syncthreads();
        float sq_t = sm_sq1[ln], dt_t = sm_dot[ln];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) { sq_t += __shfl_xor_sync(0xffffffffu, sq_t, off); dt_t += __shfl_xor_sync(0xffffffffu, dt_t, off); }
        sq_t = __shfl_sync(0xffffffffu, sq_t, 0); dt_t = __shfl_sync(0xffffffffu, dt_t, 0);
        float inv_n = (abl_inv_norm > 0.0f) ? abl_inv_norm : 1.0f, d_unit = dt_t * inv_n;
        coef = dt_t * (inv_n * inv_n * abl_s);
        rstd1 = rsqrtf(fmaxf(0.0f, sq_t + (abl_s*abl_s - 2.0f*abl_s)*d_unit*d_unit) / (float)D + post_eps);
    } else rstd1 = rsqrtf(bsum(sq1, sm_sq1) / (float)D + post_eps);
    float sq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            uint2 rpk = rr4[i]; const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&rpk);
            float2 rf0 = __bfloat1622float2(rb2[0]), rf1 = __bfloat1622float2(rb2[1]);
            float4 rv = make_float4(rf0.x, rf0.y, rf1.x, rf1.y), svj = sv[j];
            if (abl_b) { svj.x -= coef*bv[j].x; svj.y -= coef*bv[j].y; svj.z -= coef*bv[j].z; svj.w -= coef*bv[j].w; }
            if (abl_b && abl_inv_norm > 0.0f) {
                const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&pv_pk[j]);
                rv.x += svj.x * rstd1 * (1.0f + __bfloat162float(pw4[0])); rv.y += svj.y * rstd1 * (1.0f + __bfloat162float(pw4[1]));
                rv.z += svj.z * rstd1 * (1.0f + __bfloat162float(pw4[2])); rv.w += svj.w * rstd1 * (1.0f + __bfloat162float(pw4[3]));
            } else {
                int k = i * 4;
                rv.x += svj.x * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 0))); rv.y += svj.y * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
                rv.z += svj.z * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 2))); rv.w += svj.w * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
            }
            __nv_bfloat162 o2[2] = { __floats2bfloat162_rn(rv.x, rv.y), __floats2bfloat162_rn(rv.z, rv.w) };
            rr4[i] = *reinterpret_cast<const uint2*>(o2);
            sv[j] = rv; sq2 += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
        }
    }
    float rstd2 = rsqrtf(bsum(sq2, sm_sq2) / (float)D + pre_eps);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 0))),
                sv[j].y * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 1))),
                sv[j].z * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 2))),
                sv[j].w * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 3))));
            sv[j] = nv;
            if constexpr (!STATIC_SCALE) amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    float inv_gs;
    if constexpr (STATIC_SCALE) { inv_gs = 1.0f / static_scale; if (tid == 0) out_rs[row] = static_scale; }
    else {
        amax = warp_max_f32(amax); if ((tid & 31) == 0) sm_mx[tid >> 5] = amax; __syncthreads();
        float mt = sm_mx[tid & 31];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, off));
        mt = __shfl_sync(0xffffffffu, mt, 0);
        if (tid == 0) { float gs = (mt > 0.0f) ? (mt / (6.0f * 448.0f)) : 1.0f; s_inv_gs = 1.0f / gs; out_rs[row] = (mt > 0.0f) ? gs : 0.0f; }
        __syncthreads(); inv_gs = s_inv_gs;
    }
    int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) pf_store_lt_act_16(make_float4(sv[j].x*inv_gs, sv[j].y*inv_gs, sv[j].z*inv_gs, sv[j].w*inv_gs), row, i >> 2, sub4, D, lt_b, lt_bs);
    }
}

__launch_bounds__(512)
__global__ void pf_post_norm_add_bf16_res_lt_kernel(
    const __nv_bfloat16* __restrict__ mat_bf16, const float* __restrict__ in_rs, float w_s2,
    const __nv_bfloat16* __restrict__ post_w, __nv_bfloat16* __restrict__ residual,
    int M, int D, float post_eps, const float* __restrict__ abl_b, float abl_s, float abl_inv_norm)
{
    constexpr int THREADS = 512, NW = 16;
    const int row = blockIdx.x, tid = threadIdx.x, D4 = D >> 2;
    if (row >= M) return;
    const float msc = in_rs[row] * w_s2;
    const uint2* p4 = reinterpret_cast<const uint2*>(mat_bf16 + (size_t)row * D);
    uint2* rr4 = reinterpret_cast<uint2*>(residual + (size_t)row * D);
    __shared__ float sm_sq[NW], sm_dot[NW];
    float sq = 0.0f, dt = 0.0f;
    for (int i = tid; i < D4; i += THREADS) {
        uint2 pk = p4[i]; const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float4 s = make_float4(f0.x * msc, f0.y * msc, f1.x * msc, f1.y * msc);
        sq += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        if (abl_b) {
            float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
            if (abl_inv_norm > 0.0f) {
                uint2 rpw = __ldg(reinterpret_cast<const uint2*>(post_w) + i);
                const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&rpw);
                b = make_float4(b.x*(1.0f+__bfloat162float(pw4[0])), b.y*(1.0f+__bfloat162float(pw4[1])),
                                b.z*(1.0f+__bfloat162float(pw4[2])), b.w*(1.0f+__bfloat162float(pw4[3])));
            }
            dt += s.x*b.x + s.y*b.y + s.z*b.z + s.w*b.w;
        }
    }
    sq = warp_sum_f32(sq); dt = warp_sum_f32(dt);
    if ((tid & 31) == 0) { sm_sq[tid >> 5] = sq; sm_dot[tid >> 5] = dt; } __syncthreads();
    float sq_t = ((tid & 31) < NW) ? sm_sq[tid & 31] : 0.0f, dt_t = ((tid & 31) < NW) ? sm_dot[tid & 31] : 0.0f;
    #pragma unroll
    for (int off = NW >> 1; off > 0; off >>= 1) { sq_t += __shfl_xor_sync(0xffffffffu, sq_t, off); dt_t += __shfl_xor_sync(0xffffffffu, dt_t, off); }
    sq_t = __shfl_sync(0xffffffffu, sq_t, 0); dt_t = __shfl_sync(0xffffffffu, dt_t, 0);
    float coef = 0.0f, rstd;
    if (abl_b) {
        float inv_n = (abl_inv_norm > 0.0f) ? abl_inv_norm : 1.0f, d_unit = dt_t * inv_n;
        coef = dt_t * (inv_n * inv_n * abl_s);
        rstd = rsqrtf(fmaxf(0.0f, sq_t + (abl_s*abl_s - 2.0f*abl_s)*d_unit*d_unit) / (float)D + post_eps);
    } else rstd = rsqrtf(sq_t / (float)D + post_eps);
    for (int i = tid; i < D4; i += THREADS) {
        uint2 pk = p4[i]; const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&pk);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        float4 s = make_float4(f0.x * msc, f0.y * msc, f1.x * msc, f1.y * msc);
        if (abl_b) {
            float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
            if (abl_inv_norm > 0.0f) {
                uint2 rpw = __ldg(reinterpret_cast<const uint2*>(post_w) + i);
                const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&rpw);
                b = make_float4(b.x*(1.0f+__bfloat162float(pw4[0])), b.y*(1.0f+__bfloat162float(pw4[1])),
                                b.z*(1.0f+__bfloat162float(pw4[2])), b.w*(1.0f+__bfloat162float(pw4[3])));
            }
            s.x -= coef*b.x; s.y -= coef*b.y; s.z -= coef*b.z; s.w -= coef*b.w;
        }
        uint2 rpk = rr4[i]; const __nv_bfloat162* rb2 = reinterpret_cast<const __nv_bfloat162*>(&rpk);
        float2 rf0 = __bfloat1622float2(rb2[0]), rf1 = __bfloat1622float2(rb2[1]);
        int k = i * 4;
        rf0.x += s.x * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 0))); rf0.y += s.y * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
        rf1.x += s.z * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 2))); rf1.y += s.w * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
        __nv_bfloat162 o2[2] = { __floats2bfloat162_rn(rf0.x, rf0.y), __floats2bfloat162_rn(rf1.x, rf1.y) };
        rr4[i] = *reinterpret_cast<const uint2*>(o2);
    }
}

__global__ void pf_capture_tap_bf16_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst_cat, int M, int H, int n_taps, int tap_idx) {
    int m = blockIdx.y; if (m >= M) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) dst_cat[((size_t)m * n_taps + tap_idx) * H + i] = __bfloat162float(src[(size_t)m * H + i]);
}

__global__ void pf_bf16_row_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int H) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) dst[i] = __bfloat162float(src[i]);
}

inline void pf_run_lt_gemm(PfLtPlan& p, cublasLtHandle_t lt, void* ws, size_t ws_sz, cudaStream_t s,
                           const void* wq, const void* ws_sf, const void* xq, const void* xs_sf, void* d_bf16)
{
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ws_sf, sizeof(ws_sf));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &xs_sf, sizeof(xs_sf));
    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(lt, p.desc, &alpha, wq, p.lA, xq, p.lB, &beta, d_bf16, p.lC, d_bf16, p.lD, &p.algo, ws, ws_sz, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[cuBLASLt-FP4] Matmul failed st=%d (N=%d K=%d M=%d)\n", (int)st, p.N, p.K, p.M);
        std::exit(1);
    }
}
