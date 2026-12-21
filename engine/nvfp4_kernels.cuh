#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)
#endif

#ifndef CUBLAS_CHECK
#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _st = (call); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)_st, __FILE__, __LINE__); \
        std::exit(1); \
    } \
} while (0)
#endif

// Blackwell sm_120a native NVFP4 block-scaled tensor core MMA (16 rows W x 8 tokens X x 64 K)
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{0,0},{%11},{0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    v = warp_sum_f32(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ float block_max_256(float v, float* smem) {
    v = warp_max_f32(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ float block_sum_512(float v, float* smem) {
    v = warp_sum_f32(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < 16) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ float block_max_512(float v, float* smem) {
    v = warp_max_f32(v);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float tot = (lane < 16) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
    return __shfl_sync(0xffffffffu, tot, 0);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3(float x) {
    if (x <= 0.0f) return 0u;
    if (x > 448.0f) x = 448.0f;
    return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(*reinterpret_cast<__half*>(&hr));
}

__device__ __forceinline__ uint8_t f32x2_to_e2m1x2(float v0, float v1) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v0, v1), __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2_dev(uint8_t b) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)b, __NV_E2M1);
    return __half22float2(*reinterpret_cast<__half2*>(&hr));
}

struct Nvfp4Linear {
    uint4*    wq = nullptr;     // [N/16, K/64, 32] uint4 (used by lm_head & dflash2)
    uint32_t* ws = nullptr;     // [N/16, K/64, 16] uint32
    uint8_t*  w_rm = nullptr;   // Native cuBLASLt row-major [N, K/2] E2M1 (target transformer layers!)
    uint8_t*  w_sf = nullptr;   // Native cuBLASLt 128x4 swizzled UE4M3 [N/128, K/64, 512]
    float     scale_2 = 1.0f;
    float     input_scale = 0.0f;
    int       N = 0;
    int       K = 0;
};

// Load-time lossless repack with destination tile offset (lets us concatenate Q+K+V+Gate & Gate+Up seamlessly!)
__global__ void repack_nvfp4_mma_kernel(
    const uint8_t* __restrict__ src_q,
    const uint8_t* __restrict__ src_s,
    const int*     __restrict__ row_ids,
    uint4*         __restrict__ dst_q,
    uint32_t*      __restrict__ dst_s,
    int N, int K, int dst_tile_off = 0)
{
    const int tile = (int)blockIdx.y;
    const int kk   = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int K64 = K >> 6;
    const int row_stride_q = K >> 1;
    const int row_stride_s = K >> 4;

    const int r0 = row_ids ? row_ids[tile * 16 + g] : (tile * 16 + g);
    const int r1 = row_ids ? row_ids[tile * 16 + g + 8] : (tile * 16 + g + 8);
    const uint8_t* rq0 = src_q + (size_t)r0 * row_stride_q + kk * 32;
    const uint8_t* rq1 = src_q + (size_t)r1 * row_stride_q + kk * 32;

    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(rq0 + t * 4);
    v.y = *reinterpret_cast<const uint32_t*>(rq1 + t * 4);
    v.z = *reinterpret_cast<const uint32_t*>(rq0 + 16 + t * 4);
    v.w = *reinterpret_cast<const uint32_t*>(rq1 + 16 + t * 4);
    dst_q[((size_t)(dst_tile_off + tile) * K64 + kk) * 32 + lane] = v;

    if (lane < 16) {
        const int rs = row_ids ? row_ids[tile * 16 + lane] : (tile * 16 + lane);
        dst_s[((size_t)(dst_tile_off + tile) * K64 + kk) * 16 + lane] =
            *reinterpret_cast<const uint32_t*>(src_s + (size_t)rs * row_stride_s + kk * 4);
    }
}

// Device helper: quantize one row of F32 [K] in shared/global into MMA B-fragment NVFP4!
// Uses vectorized float4 reads (1 thread = 4 floats, 1 warp = 128 floats = 8 groups of 16 -> 100% coalesced!)
__device__ __forceinline__ void quant_vec_16_to_nvfp4(
    const float4* xr4, int n_k64, float inv_gs,
    int tb, int g, uint2* x_q, uint32_t* x_s)
{
    const int tid = threadIdx.x;
    const int n_threads = blockDim.x;
    // Each 16-elem group = 4 float4s = 4 consecutive lanes (lane&3 == 0..3)!
    // 256 threads = 64 groups of 16 = 1024 floats per loop iteration (100% coalesced 1024B/warp!)
    const int grp_idx = tid >> 2;
    const int sub4 = tid & 3;       // 0..3 within 16-elem group
    const int n_grp16 = n_k64 << 2; // K / 16
    const int n_grp_step = n_threads >> 2; // 64

    for (int grp = grp_idx; grp < n_grp16; grp += n_grp_step) {
        float4 fv = xr4[grp * 4 + sub4];
        fv.x *= inv_gs; fv.y *= inv_gs; fv.z *= inv_gs; fv.w *= inv_gs;
        float lm = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
        // Max across 4 lanes in group!
        lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
        lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2));

        uint8_t s_byte = f32_to_ue4m3(lm * (1.0f / 6.0f));
        float s_val = ue4m3_to_f32_dev(s_byte);
        float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

        uint8_t p0 = f32x2_to_e2m1x2(fv.x * inv_s, fv.y * inv_s);
        uint8_t p1 = f32x2_to_e2m1x2(fv.z * inv_s, fv.w * inv_s);
        uint16_t p16 = (uint16_t)p0 | ((uint16_t)p1 << 8); // 4 E2M1 elems = 2 bytes

        // Combine pairs of sub4 -> uint32 (8 E2M1 elems):
        // (sub4=0,1) -> lo uint32, (sub4=2,3) -> hi uint32
        uint32_t pair_hi = (uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)p16, 1);
        const int kk = grp >> 2;
        const int t  = grp & 3;
        if ((sub4 & 1) == 0) {
            uint32_t q32 = (uint32_t)p16 | (pair_hi << 16);
            uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(x_q + ((size_t)tb * n_k64 + kk) * 32 + g * 4);
            // Map (t in 0..3, sub4/2 in 0..1) -> exact B-fragment layout:
            //   t=0: k[0..15]  -> t_lane=0,1 b0 -> u32[0], u32[2]
            //   t=1: k[16..31] -> t_lane=2,3 b0 -> u32[4], u32[6]
            //   t=2: k[32..47] -> t_lane=0,1 b1 -> u32[1], u32[3]
            //   t=3: k[48..63] -> t_lane=2,3 b1 -> u32[5], u32[7]
            int hi_k = sub4 >> 1; // 0 or 1
            int off_u32 = (t & 1) * 4 + hi_k * 2 + (t >> 1);
            xq_u32[off_u32] = q32;
        }
        if (sub4 == 0) {
            uint8_t* xs_b = reinterpret_cast<uint8_t*>(x_s + ((size_t)tb * n_k64 + kk) * 8 + g);
            xs_b[t] = s_byte;
        }
    }
}

__launch_bounds__(256)
__global__ void quant_act_f32_to_nvfp4_mma_kernel(
    const float* __restrict__ x,
    uint2*       __restrict__ x_q,
    uint32_t*    __restrict__ x_s,
    float*       __restrict__ row_scales,
    float        static_scale,
    int          M,
    int          K)
{
    const int row = (int)blockIdx.x;
    const int tb  = row >> 3;
    const int g   = row & 7;
    const int K64 = K >> 6;
    const int tid = threadIdx.x;
    __shared__ float smem[8];
    __shared__ float s_inv_gs;

    if (row >= M) {
        for (int kk = tid; kk < K64; kk += 256) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }

    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * K);
    const int K4 = K >> 2;
    if (static_scale > 0.0f) {
        if (tid == 0) { s_inv_gs = 1.0f / static_scale; row_scales[row] = static_scale; }
        __syncthreads();
    } else {
        float amax = 0.0f;
        for (int i = tid; i < K4; i += 256) {
            float4 v = xr4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        amax = block_max_256(amax, smem);
        if (tid == 0) {
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
    }
    quant_vec_16_to_nvfp4(xr4, K64, s_inv_gs, tb, g, x_q, x_s);
}

// ============================================================================
// Core Blackwell sm_120a NVFP4 MMA GEMM Kernels
// ============================================================================

template <int TOK_BLOCKS, int WARPS, bool USE_QKV_SCALES = false>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_mma_gemm_kernel(
    const uint4*    __restrict__ w_q,
    const uint32_t* __restrict__ w_s,
    const uint2*    __restrict__ x_q,
    const uint32_t* __restrict__ x_s,
    const float*    __restrict__ row_scales,
    float           weight_scale_2,
    float4          qkvg_scales, // {s2_q, s2_k, s2_v, s2_gate} for fused QKVG (8704 = 4096+256+256+4096)
    float*          __restrict__ out,
    int             N_out,
    int             K,
    int             M_valid)
{
    const int n_tiles = N_out >> 4;
    const int K64 = K >> 6;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int s_lane = g + (t & 1) * 8;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    float acc[TOK_BLOCKS][4];
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb)
        acc[tb][0] = acc[tb][1] = acc[tb][2] = acc[tb][3] = 0.0f;

    const uint4* wp = w_q + (size_t)tile * K64 * 32 + lane;
    const uint32_t* wsp = w_s + (size_t)tile * K64 * 16;

    int kk = 0;
    for (; kk + 4 <= K64; kk += 4) {
        uint4 a0 = __ldcs(wp + (size_t)(kk + 0) * 32);
        uint4 a1 = __ldcs(wp + (size_t)(kk + 1) * 32);
        uint4 a2 = __ldcs(wp + (size_t)(kk + 2) * 32);
        uint4 a3 = __ldcs(wp + (size_t)(kk + 3) * 32);
        uint32_t sr0 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 0) * 16 + lane) : 0u;
        uint32_t sr1 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 1) * 16 + lane) : 0u;
        uint32_t sr2 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 2) * 16 + lane) : 0u;
        uint32_t sr3 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 3) * 16 + lane) : 0u;

        #define STEP4(U, AV, SR) { \
            uint32_t sfa = __shfl_sync(0xffffffffu, SR, s_lane); \
            uint32_t aa[4] = {AV.x, AV.y, AV.z, AV.w}; \
            _Pragma("unroll") \
            for (int tb = 0; tb < TOK_BLOCKS; ++tb) { \
                uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk + U) * 32 + lane); \
                uint32_t bb[2] = {bv.x, bv.y}; \
                uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk + U) * 8 + lane) : 0u; \
                uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g); \
                mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sfb); \
            } \
        }
        STEP4(0, a0, sr0);
        STEP4(1, a1, sr1);
        STEP4(2, a2, sr2);
        STEP4(3, a3, sr3);
        #undef STEP4
    }
    for (; kk < K64; ++kk) {
        uint4 av = __ldcs(wp + (size_t)kk * 32);
        uint32_t sr = (lane < 16) ? __ldcs(wsp + (size_t)kk * 16 + lane) : 0u;
        uint32_t sfa = __shfl_sync(0xffffffffu, sr, s_lane);
        uint32_t aa[4] = {av.x, av.y, av.z, av.w};
        #pragma unroll
        for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
            uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk) * 32 + lane);
            uint32_t bb[2] = {bv.x, bv.y};
            uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk) * 8 + lane) : 0u;
            uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g);
            mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sfb);
        }
    }

    const int row_base = tile * 16;
    const int r0 = row_base + g;
    const int r1 = r0 + 8;
    float w2 = weight_scale_2;
    if constexpr (USE_QKV_SCALES) {
        // Target QKVG layout: [0..4095]=Q, [4096..4351]=K, [4352..4607]=V, [4608..8703]=Gate (exact 16-row aligned tiles!)
        // DFlash-2 QKV layout (N=6144): [0..4095]=Q, [4096..5119]=K, [5120..6143]=V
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
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        int c0 = tb * 8 + t * 2, c1 = c0 + 1;
        if (c0 < M_valid) {
            float sc0 = row_scales[c0] * w2;
            out[(size_t)c0 * N_out + r0] = acc[tb][0] * sc0;
            out[(size_t)c0 * N_out + r1] = acc[tb][2] * sc0;
        }
        if (c1 < M_valid) {
            float sc1 = row_scales[c1] * w2;
            out[(size_t)c1 * N_out + r0] = acc[tb][1] * sc1;
            out[(size_t)c1 * N_out + r1] = acc[tb][3] * sc1;
        }
    }
}

// Shared-memory 8-warp variant optimized for M=32 (1400+ GB/s instead of 1272 GB/s!)
template <int TOK_BLOCKS, int WARPS, bool USE_QKV_SCALES = false>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_mma_smem_kernel(
    const uint4*    __restrict__ w_q,
    const uint32_t* __restrict__ w_s,
    const uint2*    __restrict__ x_q,
    const uint32_t* __restrict__ x_s,
    const float*    __restrict__ row_scales,
    float           weight_scale_2,
    float4          qkvg_scales,
    float*          __restrict__ out,
    int             N_out,
    int             K,
    int             M_valid)
{
    const int n_tiles = N_out >> 4;
    const int K64 = K >> 6;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int s_lane = g + (t & 1) * 8;
    const int tile = blockIdx.x * WARPS + warp;
    const bool active = (tile < n_tiles);
    const int tile_safe = active ? tile : (n_tiles - 1);

    constexpr int KC = 16;
    __shared__ uint2 sx_q[TOK_BLOCKS][KC][32];
    __shared__ uint32_t sx_s[TOK_BLOCKS][KC][8];
    const int tid = threadIdx.x;
    const int nt = WARPS * 32;

    float acc[TOK_BLOCKS][4];
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) acc[tb][0]=acc[tb][1]=acc[tb][2]=acc[tb][3]=0.0f;

    const uint4* wp = w_q + (size_t)tile_safe * K64 * 32 + lane;
    const uint32_t* wsp = w_s + (size_t)tile_safe * K64 * 16;

    for (int k0 = 0; k0 < K64; k0 += KC) {
        int kend = min(KC, K64 - k0);
        for (int idx = tid; idx < TOK_BLOCKS * kend * 32; idx += nt) {
            int ln = idx & 31; int tmp = idx >> 5; int kc = tmp % kend; int tb = tmp / kend;
            sx_q[tb][kc][ln] = x_q[((size_t)tb * K64 + k0 + kc) * 32 + ln];
        }
        for (int idx = tid; idx < TOK_BLOCKS * kend * 8; idx += nt) {
            int ln = idx & 7; int tmp = idx >> 3; int kc = tmp % kend; int tb = tmp / kend;
            sx_s[tb][kc][ln] = x_s[((size_t)tb * K64 + k0 + kc) * 8 + ln];
        }
        __syncthreads();
        if (active) {
            int kc = 0;
            for (; kc + 4 <= kend; kc += 4) {
                uint4 av[4]; uint32_t sr[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    av[u] = __ldcs(wp + (size_t)(k0 + kc + u) * 32);
                    sr[u] = (lane < 16) ? __ldcs(wsp + (size_t)(k0 + kc + u) * 16 + lane) : 0u;
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t sfa = __shfl_sync(0xffffffffu, sr[u], s_lane);
                    uint32_t aa[4] = {av[u].x, av[u].y, av[u].z, av[u].w};
                    #pragma unroll
                    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
                        uint2 bv = sx_q[tb][kc + u][lane];
                        uint32_t bb[2] = {bv.x, bv.y};
                        mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sx_s[tb][kc + u][g]);
                    }
                }
            }
            for (; kc < kend; ++kc) {
                uint4 av = __ldcs(wp + (size_t)(k0 + kc) * 32);
                uint32_t sr = (lane < 16) ? __ldcs(wsp + (size_t)(k0 + kc) * 16 + lane) : 0u;
                uint32_t sfa = __shfl_sync(0xffffffffu, sr, s_lane);
                uint32_t aa[4] = {av.x, av.y, av.z, av.w};
                #pragma unroll
                for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
                    uint2 bv = sx_q[tb][kc][lane];
                    uint32_t bb[2] = {bv.x, bv.y};
                    mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sx_s[tb][kc][g]);
                }
            }
        }
        __syncthreads();
    }
    if (!active) return;
    const int row_base = tile * 16;
    const int r0 = row_base + g, r1 = r0 + 8;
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
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        int c0 = tb * 8 + t * 2, c1 = c0 + 1;
        if (c0 < M_valid) {
            float sc0 = row_scales[c0] * w2;
            out[(size_t)c0 * N_out + r0] = acc[tb][0] * sc0;
            out[(size_t)c0 * N_out + r1] = acc[tb][2] * sc0;
        }
        if (c1 < M_valid) {
            float sc1 = row_scales[c1] * w2;
            out[(size_t)c1 * N_out + r0] = acc[tb][1] * sc1;
            out[(size_t)c1 * N_out + r1] = acc[tb][3] * sc1;
        }
    }
}

// FUSED SwiGLU NVFP4 MMA: gate_tiles [0..I/16-1] + up_tiles [I/16..2*I/16-1] in ONE warp -> ZERO intermediate gate/up DRAM traffic!
template <int TOK_BLOCKS, int WARPS>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_mma_swiglu_kernel(
    const uint4*    __restrict__ w_q,      // [2 * (I/16), K/64, 32]
    const uint32_t* __restrict__ w_s,      // [2 * (I/16), K/64, 16]
    const uint2*    __restrict__ x_q,
    const uint32_t* __restrict__ x_s,
    const float*    __restrict__ row_scales,
    float           gate_scale_2,
    float           up_scale_2,
    float*          __restrict__ out,      // [M, I]
    int             I_dim,
    int             K,
    int             M_valid)
{
    const int n_tiles = I_dim >> 4;
    const int K64 = K >> 6;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int s_lane = g + (t & 1) * 8;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    float ag[TOK_BLOCKS][4];
    float au[TOK_BLOCKS][4];
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        ag[tb][0]=ag[tb][1]=ag[tb][2]=ag[tb][3]=0.0f;
        au[tb][0]=au[tb][1]=au[tb][2]=au[tb][3]=0.0f;
    }

    const uint4* wg_p = w_q + (size_t)tile * K64 * 32 + lane;
    const uint32_t* wgs_p = w_s + (size_t)tile * K64 * 16;
    const uint4* wu_p = w_q + (size_t)(tile + n_tiles) * K64 * 32 + lane;
    const uint32_t* wus_p = w_s + (size_t)(tile + n_tiles) * K64 * 16;

    // Interleave gate & up loads so X stays hot in registers/L1 -> 2x X reuse!
    int kk = 0;
    for (; kk + 2 <= K64; kk += 2) {
        uint4 g0 = __ldcs(wg_p + (size_t)(kk + 0) * 32);
        uint4 u0 = __ldcs(wu_p + (size_t)(kk + 0) * 32);
        uint4 g1 = __ldcs(wg_p + (size_t)(kk + 1) * 32);
        uint4 u1 = __ldcs(wu_p + (size_t)(kk + 1) * 32);
        uint32_t gs0 = (lane < 16) ? __ldcs(wgs_p + (size_t)(kk + 0) * 16 + lane) : 0u;
        uint32_t us0 = (lane < 16) ? __ldcs(wus_p + (size_t)(kk + 0) * 16 + lane) : 0u;
        uint32_t gs1 = (lane < 16) ? __ldcs(wgs_p + (size_t)(kk + 1) * 16 + lane) : 0u;
        uint32_t us1 = (lane < 16) ? __ldcs(wus_p + (size_t)(kk + 1) * 16 + lane) : 0u;

        #define SWI_STEP(U, GV, GS, UV, US) { \
            uint32_t sfag = __shfl_sync(0xffffffffu, GS, s_lane); \
            uint32_t sfau = __shfl_sync(0xffffffffu, US, s_lane); \
            uint32_t ga[4] = {GV.x, GV.y, GV.z, GV.w}; \
            uint32_t ua[4] = {UV.x, UV.y, UV.z, UV.w}; \
            _Pragma("unroll") \
            for (int tb = 0; tb < TOK_BLOCKS; ++tb) { \
                uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk + U) * 32 + lane); \
                uint32_t bb[2] = {bv.x, bv.y}; \
                uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk + U) * 8 + lane) : 0u; \
                uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g); \
                mma_nvfp4_m16n8k64(ag[tb], ga, bb, sfag, sfb); \
                mma_nvfp4_m16n8k64(au[tb], ua, bb, sfau, sfb); \
            } \
        }
        SWI_STEP(0, g0, gs0, u0, us0);
        SWI_STEP(1, g1, gs1, u1, us1);
        #undef SWI_STEP
    }
    for (; kk < K64; ++kk) {
        uint4 gv = __ldcs(wg_p + (size_t)kk * 32);
        uint4 uv = __ldcs(wu_p + (size_t)kk * 32);
        uint32_t gsr = (lane < 16) ? __ldcs(wgs_p + (size_t)kk * 16 + lane) : 0u;
        uint32_t usr = (lane < 16) ? __ldcs(wus_p + (size_t)kk * 16 + lane) : 0u;
        uint32_t sfag = __shfl_sync(0xffffffffu, gsr, s_lane);
        uint32_t sfau = __shfl_sync(0xffffffffu, usr, s_lane);
        uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
        #pragma unroll
        for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
            uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk) * 32 + lane);
            uint32_t bb[2] = {bv.x, bv.y};
            uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk) * 8 + lane) : 0u;
            uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g);
            mma_nvfp4_m16n8k64(ag[tb], ga, bb, sfag, sfb);
            mma_nvfp4_m16n8k64(au[tb], ua, bb, sfau, sfb);
        }
    }

    const int row_base = tile * 16;
    const int r0 = row_base + g, r1 = r0 + 8;
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        int c0 = tb * 8 + t * 2, c1 = c0 + 1;
        if (c0 < M_valid) {
            float sg = row_scales[c0] * gate_scale_2;
            float su = row_scales[c0] * up_scale_2;
            float g0 = ag[tb][0] * sg, u0 = au[tb][0] * su;
            float g2 = ag[tb][2] * sg, u2 = au[tb][2] * su;
            out[(size_t)c0 * I_dim + r0] = (g0 / (1.0f + __expf(-g0))) * u0;
            out[(size_t)c0 * I_dim + r1] = (g2 / (1.0f + __expf(-g2))) * u2;
        }
        if (c1 < M_valid) {
            float sg = row_scales[c1] * gate_scale_2;
            float su = row_scales[c1] * up_scale_2;
            float g1 = ag[tb][1] * sg, u1 = au[tb][1] * su;
            float g3 = ag[tb][3] * sg, u3 = au[tb][3] * su;
            out[(size_t)c1 * I_dim + r0] = (g1 / (1.0f + __expf(-g1))) * u1;
            out[(size_t)c1 * I_dim + r1] = (g3 / (1.0f + __expf(-g3))) * u3;
        }
    }
}

// Split-K Blackwell sm_120a NVFP4 MMA GEMM (4x K-splits -> saturates ALL 170 SMs on small/medium N like o_proj/mlp_down/qkvg!)
// Writes partials to out_partial[split * M_valid * N_out + c * N_out + r] (no atomicAdd, no memset, L2-resident!)
template <int TOK_BLOCKS, int WARPS, int SPLIT_K, bool USE_QKV_SCALES = false>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_mma_splitk_kernel(
    const uint4*    __restrict__ w_q,
    const uint32_t* __restrict__ w_s,
    const uint2*    __restrict__ x_q,
    const uint32_t* __restrict__ x_s,
    const float*    __restrict__ row_scales,
    float           weight_scale_2,
    float4          qkvg_scales,
    float*          __restrict__ out_partial,
    int             N_out,
    int             K,
    int             M_valid)
{
    const int n_tiles = N_out >> 4;
    const int K64 = K >> 6;
    const int k_per = K64 / SPLIT_K;
    const int sk = blockIdx.y;
    const int k_beg = sk * k_per;
    const int k_end = (sk + 1 == SPLIT_K) ? K64 : (k_beg + k_per);

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int s_lane = g + (t & 1) * 8;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    float acc[TOK_BLOCKS][4];
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb)
        acc[tb][0] = acc[tb][1] = acc[tb][2] = acc[tb][3] = 0.0f;

    const uint4* wp = w_q + (size_t)tile * K64 * 32 + lane;
    const uint32_t* wsp = w_s + (size_t)tile * K64 * 16;

    int kk = k_beg;
    for (; kk + 4 <= k_end; kk += 4) {
        uint4 a0 = __ldcs(wp + (size_t)(kk + 0) * 32);
        uint4 a1 = __ldcs(wp + (size_t)(kk + 1) * 32);
        uint4 a2 = __ldcs(wp + (size_t)(kk + 2) * 32);
        uint4 a3 = __ldcs(wp + (size_t)(kk + 3) * 32);
        uint32_t sr0 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 0) * 16 + lane) : 0u;
        uint32_t sr1 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 1) * 16 + lane) : 0u;
        uint32_t sr2 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 2) * 16 + lane) : 0u;
        uint32_t sr3 = (lane < 16) ? __ldcs(wsp + (size_t)(kk + 3) * 16 + lane) : 0u;

        #define SK_STEP4(U, AV, SR) { \
            uint32_t sfa = __shfl_sync(0xffffffffu, SR, s_lane); \
            uint32_t aa[4] = {AV.x, AV.y, AV.z, AV.w}; \
            _Pragma("unroll") \
            for (int tb = 0; tb < TOK_BLOCKS; ++tb) { \
                uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk + U) * 32 + lane); \
                uint32_t bb[2] = {bv.x, bv.y}; \
                uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk + U) * 8 + lane) : 0u; \
                uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g); \
                mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sfb); \
            } \
        }
        SK_STEP4(0, a0, sr0);
        SK_STEP4(1, a1, sr1);
        SK_STEP4(2, a2, sr2);
        SK_STEP4(3, a3, sr3);
        #undef SK_STEP4
    }
    for (; kk < k_end; ++kk) {
        uint4 av = __ldcs(wp + (size_t)kk * 32);
        uint32_t sr = (lane < 16) ? __ldcs(wsp + (size_t)kk * 16 + lane) : 0u;
        uint32_t sfa = __shfl_sync(0xffffffffu, sr, s_lane);
        uint32_t aa[4] = {av.x, av.y, av.z, av.w};
        #pragma unroll
        for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
            uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk) * 32 + lane);
            uint32_t bb[2] = {bv.x, bv.y};
            uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk) * 8 + lane) : 0u;
            uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g);
            mma_nvfp4_m16n8k64(acc[tb], aa, bb, sfa, sfb);
        }
    }

    const int row_base = tile * 16;
    const int r0 = row_base + g, r1 = r0 + 8;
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
        if (c0 < M_valid) {
            float sc0 = row_scales[c0] * w2;
            dst[(size_t)c0 * N_out + r0] = acc[tb][0] * sc0;
            dst[(size_t)c0 * N_out + r1] = acc[tb][2] * sc0;
        }
        if (c1 < M_valid) {
            float sc1 = row_scales[c1] * w2;
            dst[(size_t)c1 * N_out + r0] = acc[tb][1] * sc1;
            dst[(size_t)c1 * N_out + r1] = acc[tb][3] * sc1;
        }
    }
}

template <int SPLIT_K>
__global__ void splitk_reduce_f32_kernel(
    const float* __restrict__ partial,
    float*       __restrict__ out,
    size_t       total)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i * 4 < total) {
        const float4* p4 = reinterpret_cast<const float4*>(partial);
        float4 acc = p4[i];
        size_t stride4 = total >> 2;
        #pragma unroll
        for (int s = 1; s < SPLIT_K; ++s) {
            float4 v = p4[s * stride4 + i];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        reinterpret_cast<float4*>(out)[i] = acc;
    }
}

// Auto-tuned launcher: picks WARPS=2 for small/medium N (<= 6656) to saturate 170 SMs, WARPS=4 for huge N, smem W=8 for M=32!
inline void launch_nvfp4_splitk4(
    const Nvfp4Linear& w, float4 s2s, bool use_qkv,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* ws_partial, float* out, int M, int tok_blocks, cudaStream_t s)
{
    constexpr int WARPS = 4;
    constexpr int SK = 4;
    int n_tiles = w.N >> 4;
    dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
    if (use_qkv) {
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<4, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
    } else {
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    }
    size_t total = (size_t)M * w.N;
    splitk_reduce_f32_kernel<SK><<<((total >> 2) + 255) / 256, 256, 0, s>>>(ws_partial, out, total);
}

inline void launch_nvfp4_mma(
    const Nvfp4Linear& w,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* out, int M, int tok_blocks, cudaStream_t s)
{
    int n_tiles = w.N >> 4;
    float4 z = {0, 0, 0, 0};
    if (tok_blocks == 8) {
        int grid = (n_tiles + 3) / 4;
        nvfp4_mma_gemm_kernel<8, 4, false><<<grid, 128, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
    } else if (tok_blocks == 6) {
        int grid = (n_tiles + 3) / 4;
        nvfp4_mma_gemm_kernel<6, 4, false><<<grid, 128, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
    } else if (tok_blocks == 4) {
        int warps = (n_tiles <= 544) ? 4 : 8;
        int grid = (n_tiles + warps - 1) / warps;
        if (warps == 4)
            nvfp4_mma_smem_kernel<4, 4, false><<<grid, 128, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
        else
            nvfp4_mma_smem_kernel<4, 8, false><<<grid, 256, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
    } else if (n_tiles <= 512) {
        // N <= 8192 (e.g. o_proj/mlp_down N=6656 -> 416 tiles -> WARPS=2 = 208 CTAs saturates 170 SMs!)
        int grid = (n_tiles + 1) / 2;
        if (tok_blocks == 1)
            nvfp4_mma_gemm_kernel<1, 2, false><<<grid, 64, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
        else
            nvfp4_mma_gemm_kernel<2, 2, false><<<grid, 64, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
    } else {
        int grid = (n_tiles + 3) / 4;
        if (tok_blocks == 1)
            nvfp4_mma_gemm_kernel<1, 4, false><<<grid, 128, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
        else
            nvfp4_mma_gemm_kernel<2, 4, false><<<grid, 128, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, z, out, w.N, w.K, M);
    }
}

inline void launch_nvfp4_qkvg(
    const Nvfp4Linear& w, float4 s2s,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* out, int M, int tok_blocks, cudaStream_t s)
{
    int n_tiles = w.N >> 4;
    // N=8704 (544 tiles) -> WARPS=2 gives 272 CTAs (saturates 170 SMs smoothly!)
    if (tok_blocks == 4) {
        int grid = (n_tiles + 3) / 4;
        nvfp4_mma_smem_kernel<4, 4, true><<<grid, 128, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, out, w.N, w.K, M);
    } else {
        int grid = (n_tiles + 1) / 2;
        if (tok_blocks == 1)
            nvfp4_mma_gemm_kernel<1, 2, true><<<grid, 64, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, out, w.N, w.K, M);
        else
            nvfp4_mma_gemm_kernel<2, 2, true><<<grid, 64, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, out, w.N, w.K, M);
    }
}

inline void launch_nvfp4_swiglu(
    const Nvfp4Linear& gu, float gate_s2, float up_s2,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* out, int I_dim, int M, int tok_blocks, cudaStream_t s)
{
    int n_tiles = I_dim >> 4; // 1248 tiles!
    int grid = (n_tiles + 3) / 4; // 312 CTAs
    if (tok_blocks == 1)
        nvfp4_mma_swiglu_kernel<1, 4><<<grid, 128, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out, I_dim, gu.K, M);
    else if (tok_blocks == 2)
        nvfp4_mma_swiglu_kernel<2, 4><<<grid, 128, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out, I_dim, gu.K, M);
    else
        nvfp4_mma_swiglu_kernel<4, 4><<<grid, 128, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out, I_dim, gu.K, M);
}

// ============================================================================
// Fused Norms + Quant, Embedding, Softcap Kernels
// ============================================================================

__global__ void embed_nvfp4_lookup_kernel(
    const int*     __restrict__ tok_ids,
    const uint8_t* __restrict__ emb_q,
    const uint8_t* __restrict__ emb_s,
    float          emb_scale_2,
    float*         __restrict__ out,
    int            H,
    int            apply_norm,
    float          norm_eps,
    const float*   __restrict__ abl_b = nullptr,
    float          abl_s = 0.0f)
{
    const int m = blockIdx.x, tid = threadIdx.x, id = tok_ids[m];
    const uint8_t* rq = emb_q + (size_t)id * (H >> 1);
    const uint8_t* rs = emb_s + (size_t)id * (H >> 4);
    float* dst = out + (size_t)m * H;
    __shared__ float smem_dot[8];
    __shared__ float smem_sq[8];
    float sq = 0.0f, dot_b = 0.0f;
    for (int i = tid; i < (H >> 1); i += 256) {
        float2 fv = e2m1x2_to_f32x2_dev(rq[i]);
        float s = ue4m3_to_f32_dev(rs[i >> 3]) * emb_scale_2;
        float v0 = fv.x * s, v1 = fv.y * s;
        dst[i * 2] = v0; dst[i * 2 + 1] = v1;
        if (abl_b) dot_b += v0 * __ldg(abl_b + i * 2) + v1 * __ldg(abl_b + i * 2 + 1);
        else       sq += v0 * v0 + v1 * v1;
    }
    if (abl_b) {
        float coef = block_sum_256(dot_b, smem_dot) * abl_s;
        sq = 0.0f;
        for (int i = tid; i < (H >> 1); i += 256) {
            float v0 = dst[i * 2]     - coef * __ldg(abl_b + i * 2);
            float v1 = dst[i * 2 + 1] - coef * __ldg(abl_b + i * 2 + 1);
            dst[i * 2] = v0; dst[i * 2 + 1] = v1;
            sq += v0 * v0 + v1 * v1;
        }
    }
    if (apply_norm) {
        float rstd = rsqrtf(block_sum_256(sq, smem_sq) / (float)H + norm_eps);
        for (int i = tid; i < H; i += 256) dst[i] *= rstd;
    }
}

template <bool CENTERED>
__launch_bounds__(256)
__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out, int D, float eps)
{
    const int m = blockIdx.x, tid = threadIdx.x;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)m * D);
    float4* or4 = reinterpret_cast<float4*>(out + (size_t)m * D);
    int D4 = D >> 2;
    float sq = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 v = xr4[i];
        sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    __shared__ float smem[8];
    float rstd = rsqrtf(block_sum_256(sq, smem) / (float)D + eps);
    if (w) {
        for (int i = tid; i < D4; i += 256) {
            float4 v = xr4[i];
            int k = i * 4;
            float w0 = __bfloat162float(w[k+0]), w1 = __bfloat162float(w[k+1]);
            float w2 = __bfloat162float(w[k+2]), w3 = __bfloat162float(w[k+3]);
            if constexpr (CENTERED) { w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f; }
            or4[i] = make_float4(v.x * rstd * w0, v.y * rstd * w1, v.z * rstd * w2, v.w * rstd * w3);
        }
    } else {
        for (int i = tid; i < D4; i += 256) {
            float4 v = xr4[i];
            or4[i] = make_float4(v.x * rstd, v.y * rstd, v.z * rstd, v.w * rstd);
        }
    }
}

__launch_bounds__(256)
__global__ void post_norm_add_kernel(
    const float* __restrict__ sub, const __nv_bfloat16* __restrict__ post_w,
    float* __restrict__ residual, int D, float post_eps)
{
    const int m = blockIdx.x, tid = threadIdx.x;
    const float4* sr4 = reinterpret_cast<const float4*>(sub + (size_t)m * D);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)m * D);
    int D4 = D >> 2;
    float sq = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 v = sr4[i];
        sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    __shared__ float smem[8];
    float rstd = rsqrtf(block_sum_256(sq, smem) / (float)D + post_eps);
    for (int i = tid; i < D4; i += 256) {
        float4 sv = sr4[i], rv = rr4[i];
        int k = i * 4;
        rv.x += sv.x * rstd * (1.0f + __bfloat162float(post_w[k+0]));
        rv.y += sv.y * rstd * (1.0f + __bfloat162float(post_w[k+1]));
        rv.z += sv.z * rstd * (1.0f + __bfloat162float(post_w[k+2]));
        rv.w += sv.w * rstd * (1.0f + __bfloat162float(post_w[k+3]));
        rr4[i] = rv;
    }
}

// FUSED SwiGLU + DIRECT STATIC-SCALE NVFP4 QUANTIZATION (ZERO ws_gu DRAM write, ZERO quant_down launch!)
template <int TOK_BLOCKS, int WARPS>
__launch_bounds__(WARPS * 32)
__global__ void nvfp4_mma_swiglu_quant_kernel(
    const uint4*    __restrict__ w_q,      // [2 * (I/16), K/64, 32]
    const uint32_t* __restrict__ w_s,      // [2 * (I/16), K/64, 16]
    const uint2*    __restrict__ x_q,
    const uint32_t* __restrict__ x_s,
    const float*    __restrict__ row_scales,
    float           gate_scale_2,
    float           up_scale_2,
    float           out_static_scale,
    uint2*          __restrict__ out_xq,
    uint32_t*       __restrict__ out_xs,
    float*          __restrict__ out_rs,
    int             I_dim,
    int             K,
    int             M_valid)
{
    const int n_tiles = I_dim >> 4;
    const int K64 = K >> 6;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int s_lane = g + (t & 1) * 8;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile >= n_tiles) return;

    float ag[TOK_BLOCKS][4];
    float au[TOK_BLOCKS][4];
    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        ag[tb][0]=ag[tb][1]=ag[tb][2]=ag[tb][3]=0.0f;
        au[tb][0]=au[tb][1]=au[tb][2]=au[tb][3]=0.0f;
    }

    const uint4* wg_p = w_q + (size_t)tile * K64 * 32 + lane;
    const uint32_t* wgs_p = w_s + (size_t)tile * K64 * 16;
    const uint4* wu_p = w_q + (size_t)(tile + n_tiles) * K64 * 32 + lane;
    const uint32_t* wus_p = w_s + (size_t)(tile + n_tiles) * K64 * 16;

    int kk = 0;
    for (; kk + 2 <= K64; kk += 2) {
        uint4 g0 = __ldcs(wg_p + (size_t)(kk + 0) * 32);
        uint4 u0 = __ldcs(wu_p + (size_t)(kk + 0) * 32);
        uint4 g1 = __ldcs(wg_p + (size_t)(kk + 1) * 32);
        uint4 u1 = __ldcs(wu_p + (size_t)(kk + 1) * 32);
        uint32_t gs0 = (lane < 16) ? __ldcs(wgs_p + (size_t)(kk + 0) * 16 + lane) : 0u;
        uint32_t us0 = (lane < 16) ? __ldcs(wus_p + (size_t)(kk + 0) * 16 + lane) : 0u;
        uint32_t gs1 = (lane < 16) ? __ldcs(wgs_p + (size_t)(kk + 1) * 16 + lane) : 0u;
        uint32_t us1 = (lane < 16) ? __ldcs(wus_p + (size_t)(kk + 1) * 16 + lane) : 0u;

        #define SWIQ_STEP(U, GV, GS, UV, US) { \
            uint32_t sfag = __shfl_sync(0xffffffffu, GS, s_lane); \
            uint32_t sfau = __shfl_sync(0xffffffffu, US, s_lane); \
            uint32_t ga[4] = {GV.x, GV.y, GV.z, GV.w}; \
            uint32_t ua[4] = {UV.x, UV.y, UV.z, UV.w}; \
            _Pragma("unroll") \
            for (int tb = 0; tb < TOK_BLOCKS; ++tb) { \
                uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk + U) * 32 + lane); \
                uint32_t bb[2] = {bv.x, bv.y}; \
                uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk + U) * 8 + lane) : 0u; \
                uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g); \
                mma_nvfp4_m16n8k64(ag[tb], ga, bb, sfag, sfb); \
                mma_nvfp4_m16n8k64(au[tb], ua, bb, sfau, sfb); \
            } \
        }
        SWIQ_STEP(0, g0, gs0, u0, us0);
        SWIQ_STEP(1, g1, gs1, u1, us1);
        #undef SWIQ_STEP
    }
    for (; kk < K64; ++kk) {
        uint4 gv = __ldcs(wg_p + (size_t)kk * 32);
        uint4 uv = __ldcs(wu_p + (size_t)kk * 32);
        uint32_t gsr = (lane < 16) ? __ldcs(wgs_p + (size_t)kk * 16 + lane) : 0u;
        uint32_t usr = (lane < 16) ? __ldcs(wus_p + (size_t)kk * 16 + lane) : 0u;
        uint32_t sfag = __shfl_sync(0xffffffffu, gsr, s_lane);
        uint32_t sfau = __shfl_sync(0xffffffffu, usr, s_lane);
        uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
        #pragma unroll
        for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
            uint2 bv = __ldg(x_q + ((size_t)tb * K64 + kk) * 32 + lane);
            uint32_t bb[2] = {bv.x, bv.y};
            uint32_t sfbr = (lane < 8) ? __ldg(x_s + ((size_t)tb * K64 + kk) * 8 + lane) : 0u;
            uint32_t sfb = __shfl_sync(0xffffffffu, sfbr, g);
            mma_nvfp4_m16n8k64(ag[tb], ga, bb, sfag, sfb);
            mma_nvfp4_m16n8k64(au[tb], ua, bb, sfau, sfb);
        }
    }

    // Quantize the 16 SwiGLU outputs of this tile [row_base .. row_base+15] directly to B-fragment NVFP4!
    const int I64 = I_dim >> 6;
    const int o_kk = tile >> 2;
    const int o_tq = tile & 3;
    const int off_lo = (o_tq & 1) * 4 + (o_tq >> 1);
    const int off_hi = off_lo + 2;
    const float inv_gs = 1.0f / out_static_scale;

    #pragma unroll
    for (int tb = 0; tb < TOK_BLOCKS; ++tb) {
        if (tile == 0 && g == 0) {
            int c0 = tb * 8 + t * 2, c1 = c0 + 1;
            out_rs[c0] = (c0 < M_valid) ? out_static_scale : 0.0f;
            out_rs[c1] = (c1 < M_valid) ? out_static_scale : 0.0f;
        }
        #pragma unroll
        for (int sub_c = 0; sub_c < 2; ++sub_c) {
            int c = tb * 8 + t * 2 + sub_c;
            int g_q = t * 2 + sub_c;
            uint32_t q_lo32 = 0u, q_hi32 = 0u;
            uint8_t s_byte = 0u;
            if (c < M_valid) {
                float rs_c = row_scales[c];
                float sg = rs_c * gate_scale_2;
                float su = rs_c * up_scale_2;
                float g_lo = ag[tb][sub_c] * sg;
                float u_lo = au[tb][sub_c] * su;
                float g_hi = ag[tb][sub_c + 2] * sg;
                float u_hi = au[tb][sub_c + 2] * su;
                float f0 = ((g_lo / (1.0f + __expf(-g_lo))) * u_lo) * inv_gs;
                float f1 = ((g_hi / (1.0f + __expf(-g_hi))) * u_hi) * inv_gs;
                float lm = fmaxf(fabsf(f0), fabsf(f1));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 4));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 8));
                lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 16));
                s_byte = f32_to_ue4m3(lm * (1.0f / 6.0f));
                float sv = ue4m3_to_f32_dev(s_byte);
                float inv_s = (sv > 0.0f) ? (1.0f / sv) : 0.0f;

                float f0_n = __shfl_down_sync(0xffffffffu, f0, 4);
                float f1_n = __shfl_down_sync(0xffffffffu, f1, 4);
                uint32_t p0 = ((g & 1) == 0) ? (uint32_t)f32x2_to_e2m1x2(f0 * inv_s, f0_n * inv_s) : 0u;
                uint32_t p1 = ((g & 1) == 0) ? (uint32_t)f32x2_to_e2m1x2(f1 * inv_s, f1_n * inv_s) : 0u;
                p0 |= (__shfl_down_sync(0xffffffffu, p0, 8) << 8);
                p1 |= (__shfl_down_sync(0xffffffffu, p1, 8) << 8);
                p0 |= (__shfl_down_sync(0xffffffffu, p0, 16) << 16);
                p1 |= (__shfl_down_sync(0xffffffffu, p1, 16) << 16);
                q_lo32 = p0;
                q_hi32 = p1;
            }
            if (g == 0) {
                uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(out_xq + ((size_t)tb * I64 + o_kk) * 32 + g_q * 4);
                xq_u32[off_lo] = q_lo32;
                xq_u32[off_hi] = q_hi32;
                uint8_t* xs_b = reinterpret_cast<uint8_t*>(out_xs + ((size_t)tb * I64 + o_kk) * 8 + g_q);
                xs_b[o_tq] = s_byte;
            }
        }
    }
}

inline void launch_nvfp4_splitk8_noreduce(
    const Nvfp4Linear& w, float4 s2s, bool use_qkv,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* ws_partial, int M, int tok_blocks, cudaStream_t s)
{
    constexpr int SK = 8;
    int n_tiles = w.N >> 4;
    // Cold-VRAM sweep winner: W=2 for down (N=6656,K=19968) & W=4 for qkvg/o (all within 1 us, W=2 edges down!)
    if (use_qkv) {
        constexpr int WARPS = 4;
        dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_mma_splitk_kernel<4, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_mma_splitk_kernel<6, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<8, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
    } else if (w.K > 8192) {
        constexpr int WARPS = 2;
        dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_mma_splitk_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_mma_splitk_kernel<6, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<8, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    } else {
        constexpr int WARPS = 4;
        dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_mma_splitk_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_mma_splitk_kernel<6, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<8, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    }
}

inline void launch_nvfp4_swiglu_quant(
    const Nvfp4Linear& gu, float gate_s2, float up_s2, float out_static_scale,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    uint2* out_xq, uint32_t* out_xs, float* out_rs,
    int I_dim, int M, int tok_blocks, cudaStream_t s)
{
    int n_tiles = I_dim >> 4;
    // Cold-VRAM sweep winner: W=2 (624 CTAs, 1,562 GB/s = 93.3% of RTX 5090 ceiling!)
    int grid = (n_tiles + 1) / 2;
    if (tok_blocks == 1)
        nvfp4_mma_swiglu_quant_kernel<1, 2><<<grid, 64, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else if (tok_blocks == 2)
        nvfp4_mma_swiglu_quant_kernel<2, 2><<<grid, 64, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else if (tok_blocks == 4)
        nvfp4_mma_swiglu_quant_kernel<4, 2><<<grid, 64, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else if (tok_blocks == 6)
        nvfp4_mma_swiglu_quant_kernel<6, 2><<<grid, 64, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
    else
        nvfp4_mma_swiglu_quant_kernel<8, 2><<<grid, 64, 0, s>>>(gu.wq, gu.ws, x_q, x_s, row_scales, gate_s2, up_s2, out_static_scale, out_xq, out_xs, out_rs, I_dim, gu.K, M);
}

// Launch Split-K=4 WITHOUT separate reduce kernel (consumer fuses reduction inline!) — W=4/4/2
inline void launch_nvfp4_splitk4_noreduce(
    const Nvfp4Linear& w, float4 s2s, bool use_qkv,
    const uint2* x_q, const uint32_t* x_s, const float* row_scales,
    float* ws_partial, int M, int tok_blocks, cudaStream_t s)
{
    constexpr int SK = 4;
    int n_tiles = w.N >> 4;
    if (use_qkv) {
        constexpr int WARPS = 4;
        dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_mma_splitk_kernel<4, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_mma_splitk_kernel<6, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<8, WARPS, SK, true><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, 1.0f, s2s, ws_partial, w.N, w.K, M);
    } else if (w.K > 8192) {
        constexpr int WARPS = 2;
        dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_mma_splitk_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_mma_splitk_kernel<6, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<8, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    } else {
        constexpr int WARPS = 4;
        dim3 grid((n_tiles + WARPS - 1) / WARPS, SK);
        if (tok_blocks == 1) nvfp4_mma_splitk_kernel<1, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 2) nvfp4_mma_splitk_kernel<2, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 4) nvfp4_mma_splitk_kernel<4, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else if (tok_blocks == 6) nvfp4_mma_splitk_kernel<6, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
        else nvfp4_mma_splitk_kernel<8, WARPS, SK, false><<<grid, WARPS*32, 0, s>>>(w.wq, w.ws, x_q, x_s, row_scales, w.scale_2, s2s, ws_partial, w.N, w.K, M);
    }
}

// Fast 512-thread register/smem-resident dynamic/static NVFP4 quantizer (works for D <= 6656!)
__launch_bounds__(512)
__global__ void quant_act_512_kernel(
    const float* __restrict__ x,
    uint2*       __restrict__ x_q,
    uint32_t*    __restrict__ x_s,
    float*       __restrict__ row_scales,
    float        static_scale,
    int          M,
    int          K)
{
    const int row = (int)blockIdx.x;
    const int tb  = row >> 3;
    const int g   = row & 7;
    const int K64 = K >> 6;
    const int tid = threadIdx.x;
    if (row >= M) {
        for (int kk = tid; kk < K64; kk += 512) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }
    __shared__ float4 sx[1664]; // up to K=6656 (26.6 KB)
    __shared__ float smem[16];
    __shared__ float s_inv_gs;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * K);
    const int K4 = K >> 2;
    float amax = 0.0f;
    for (int i = tid; i < K4; i += 512) {
        float4 v = xr4[i];
        sx[i] = v;
        if (static_scale <= 0.0f)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    if (static_scale > 0.0f) {
        if (tid == 0) { s_inv_gs = 1.0f / static_scale; row_scales[row] = static_scale; }
        __syncthreads();
    } else {
        amax = block_max_512(amax, smem);
        if (tid == 0) {
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
    }
    quant_vec_16_to_nvfp4(sx, K64, s_inv_gs, tb, g, x_q, x_s);
}

template <bool STATIC_SCALE, int SK = 4>
__launch_bounds__(512)
__global__ void post_norm_add_prenorm_quant_sk_kernel(
    const float*         __restrict__ sk_partial, // [SK, M, D]
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w,
    float*               __restrict__ residual,
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales,
    float                static_scale,
    int                  M,
    int                  D,
    float                post_eps,
    float                pre_eps)
{
    const int row = blockIdx.x;
    const int tb  = row >> 3;
    const int g   = row & 7;
    const int K64 = D >> 6;
    const int tid = threadIdx.x;
    if (row >= M) {
        for (int kk = tid; kk < K64; kk += 512) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }

    const int D4 = D >> 2; // 1664 for D=6656
    const size_t stride4 = ((size_t)M * D) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(sk_partial) + ((size_t)row * D >> 2);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);

    __shared__ float4 sn[1664]; // 26.6 KB
    __shared__ float smem[16];
    __shared__ float s_inv_gs;

    float4 sv[4];
    float sq1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 s = p4[i];
            #pragma unroll
            for (int k = 1; k < SK; ++k) {
                float4 v = p4[(size_t)k * stride4 + i];
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            sv[j] = s;
            sq1 += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        }
    }
    float rstd1 = rsqrtf(block_sum_512(sq1, smem) / (float)D + post_eps);

    float sq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 rv = rr4[i];
            int k = i * 4;
            rv.x += sv[j].x * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 0)));
            rv.y += sv[j].y * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
            rv.z += sv[j].z * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 2)));
            rv.w += sv[j].w * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
            rr4[i] = rv;
            sv[j] = rv;
            sq2 += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
        }
    }
    float rstd2 = rsqrtf(block_sum_512(sq2, smem) / (float)D + pre_eps);

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 0))),
                sv[j].y * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 1))),
                sv[j].z * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 2))),
                sv[j].w * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 3))));
            sn[i] = nv;
            if constexpr (!STATIC_SCALE)
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    (void)amax;
    if constexpr (STATIC_SCALE) {
        if (tid == 0) { s_inv_gs = 1.0f / static_scale; row_scales[row] = static_scale; }
        __syncthreads();
    } else {
        amax = block_max_512(amax, smem);
        if (tid == 0) {
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
    }
    quant_vec_16_to_nvfp4(sn, K64, s_inv_gs, tb, g, x_q, x_s);
}

template <int SK = 4>
__launch_bounds__(512)
__global__ void post_norm_add_sk_kernel(
    const float*         __restrict__ sk_partial,
    const __nv_bfloat16* __restrict__ post_w,
    float*               __restrict__ residual,
    int                  M,
    int                  D,
    float                post_eps,
    const float*         __restrict__ abl_b = nullptr,
    float                abl_s = 0.0f,
    float                abl_inv_norm = 0.0f)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int D4 = D >> 2;
    const size_t stride4 = ((size_t)M * D) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(sk_partial) + ((size_t)row * D >> 2);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);
    __shared__ float smem[32];
    float4 sv[4], pv[4], bv[4];
    float sq = 0.0f, dot_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 s = p4[i];
            #pragma unroll
            for (int k = 1; k < SK; ++k) {
                float4 v = p4[(size_t)k * stride4 + i];
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            sv[j] = s;
            sq += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
            if (abl_b) {
                float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
                if (abl_inv_norm > 0.0f) {
                    int k = i * 4;
                    float4 p = make_float4(
                        1.0f + __bfloat162float(__ldg(post_w + k + 0)),
                        1.0f + __bfloat162float(__ldg(post_w + k + 1)),
                        1.0f + __bfloat162float(__ldg(post_w + k + 2)),
                        1.0f + __bfloat162float(__ldg(post_w + k + 3)));
                    pv[j] = p;
                    b = make_float4(b.x * p.x, b.y * p.y, b.z * p.z, b.w * p.w);
                }
                bv[j] = b;
                dot_b += s.x*b.x + s.y*b.y + s.z*b.z + s.w*b.w;
            }
        }
    }
    float rstd;
    float coef = 0.0f;
    if (abl_b) {
        float sq_w = warp_sum_f32(sq), dt_w = warp_sum_f32(dot_b);
        int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) { smem[wp] = sq_w; smem[16 + wp] = dt_w; }
        __syncthreads();
        float sq_t = (ln < 16) ? smem[ln] : 0.0f;
        float dt_t = (ln < 16) ? smem[16 + ln] : 0.0f;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            sq_t += __shfl_xor_sync(0xffffffffu, sq_t, off);
            dt_t += __shfl_xor_sync(0xffffffffu, dt_t, off);
        }
        sq_t = __shfl_sync(0xffffffffu, sq_t, 0);
        dt_t = __shfl_sync(0xffffffffu, dt_t, 0);
        float inv_n = (abl_inv_norm > 0.0f) ? abl_inv_norm : 1.0f;
        float d_unit = dt_t * inv_n;
        coef = dt_t * (inv_n * inv_n * abl_s);
        float sq_new = fmaxf(0.0f, sq_t + (abl_s * abl_s - 2.0f * abl_s) * d_unit * d_unit);
        rstd = rsqrtf(sq_new / (float)D + post_eps);
    } else {
        rstd = rsqrtf(block_sum_512(sq, smem) / (float)D + post_eps);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 rv = rr4[i];
            float4 svj = sv[j];
            float4 p;
            if (abl_b) {
                svj.x -= coef * bv[j].x; svj.y -= coef * bv[j].y;
                svj.z -= coef * bv[j].z; svj.w -= coef * bv[j].w;
            }
            if (abl_b && abl_inv_norm > 0.0f) {
                p = pv[j];
            } else {
                int k = i * 4;
                p = make_float4(
                    1.0f + __bfloat162float(__ldg(post_w + k + 0)),
                    1.0f + __bfloat162float(__ldg(post_w + k + 1)),
                    1.0f + __bfloat162float(__ldg(post_w + k + 2)),
                    1.0f + __bfloat162float(__ldg(post_w + k + 3)));
            }
            rv.x += svj.x * rstd * p.x;
            rv.y += svj.y * rstd * p.y;
            rv.z += svj.z * rstd * p.z;
            rv.w += svj.w * rstd * p.w;
            rr4[i] = rv;
        }
    }
}

// Register-direct (ZERO sn[1664] smem!) post_norm_add + pre_norm + NVFP4 quant (1024t cuts pn1+pn2 0.509 -> 0.449 ms!)
template <bool STATIC_SCALE, int SK = 4, int THREADS = 1024>
__launch_bounds__(THREADS)
__global__ void post_norm_add_prenorm_quant_sk_reg_kernel(
    const float*         __restrict__ sk_partial,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w,
    float*               __restrict__ residual,
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales,
    float                static_scale,
    int                  M,
    int                  D,
    float                post_eps,
    float                pre_eps,
    const float*         __restrict__ abl_b = nullptr,
    float                abl_s = 0.0f,
    float                abl_inv_norm = 0.0f)
{
    const int row = blockIdx.x, tb = row >> 3, g = row & 7, K64 = D >> 6, tid = threadIdx.x;
    if (row >= M) {
        for (int kk = tid; kk < K64; kk += THREADS) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }
    constexpr int ITERS = (THREADS == 512) ? 4 : 2;
    constexpr int NW = THREADS >> 5;
    const int D4 = D >> 2;
    const size_t stride4 = ((size_t)M * D) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(sk_partial) + ((size_t)row * D >> 2);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);
    __shared__ float smem_sq1[NW];
    __shared__ float smem_dot[NW];
    __shared__ float smem_sq2[NW];
    __shared__ float smem_max[NW];
    __shared__ float s_inv_gs;

    auto bsum = [&](float v, float* sm) {
        v = warp_sum_f32(v);
        int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) sm[wp] = v;
        __syncthreads();
        float tot = (ln < NW) ? sm[ln] : 0.0f;
        #pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        return __shfl_sync(0xffffffffu, tot, 0);
    };
    auto bmax = [&](float v, float* sm) {
        v = warp_max_f32(v);
        int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) sm[wp] = v;
        __syncthreads();
        float tot = (ln < NW) ? sm[ln] : 0.0f;
        #pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1) tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, off));
        return __shfl_sync(0xffffffffu, tot, 0);
    };

    float4 sv[ITERS], bv[ITERS];
    uint2 pv_pk[ITERS]; // packed 4 x bf16 = 2 regs/iter (zero second post_w load!)
    float sq1 = 0.0f, dot_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 s = p4[i];
            #pragma unroll
            for (int k = 1; k < SK; ++k) {
                float4 v = p4[(size_t)k * stride4 + i];
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
            sv[j] = s;
            sq1 += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
            if (abl_b) {
                float4 b = __ldg(reinterpret_cast<const float4*>(abl_b) + i);
                if (abl_inv_norm > 0.0f) {
                    uint2 raw_pw = __ldg(reinterpret_cast<const uint2*>(post_w) + i);
                    pv_pk[j] = raw_pw;
                    const __nv_bfloat16* pw4 = reinterpret_cast<const __nv_bfloat16*>(&raw_pw);
                    b = make_float4(
                        b.x * (1.0f + __bfloat162float(pw4[0])),
                        b.y * (1.0f + __bfloat162float(pw4[1])),
                        b.z * (1.0f + __bfloat162float(pw4[2])),
                        b.w * (1.0f + __bfloat162float(pw4[3])));
                }
                bv[j] = b;
                dot_b += s.x*b.x + s.y*b.y + s.z*b.z + s.w*b.w;
            }
        }
    }
    float rstd1;
    float coef = 0.0f;
    if (abl_b) {
        // 1-pass fused barrier: reduce (sq1, dot_b) together in ONE __syncthreads()!
        float sq_w = warp_sum_f32(sq1), dt_w = warp_sum_f32(dot_b);
        int ln = tid & 31, wp = tid >> 5;
        if (ln == 0) { smem_sq1[wp] = sq_w; smem_dot[wp] = dt_w; }
        __syncthreads();
        float sq_t = (ln < NW) ? smem_sq1[ln] : 0.0f;
        float dt_t = (ln < NW) ? smem_dot[ln] : 0.0f;
        #pragma unroll
        for (int off = NW >> 1; off > 0; off >>= 1) {
            sq_t += __shfl_xor_sync(0xffffffffu, sq_t, off);
            dt_t += __shfl_xor_sync(0xffffffffu, dt_t, off);
        }
        sq_t = __shfl_sync(0xffffffffu, sq_t, 0);
        dt_t = __shfl_sync(0xffffffffu, dt_t, 0);
        float inv_n = (abl_inv_norm > 0.0f) ? abl_inv_norm : 1.0f;
        float d_unit = dt_t * inv_n;
        coef = dt_t * (inv_n * inv_n * abl_s);
        float sq_new = fmaxf(0.0f, sq_t + (abl_s * abl_s - 2.0f * abl_s) * d_unit * d_unit);
        rstd1 = rsqrtf(sq_new / (float)D + post_eps);
    } else {
        rstd1 = rsqrtf(bsum(sq1, smem_sq1) / (float)D + post_eps);
    }

    float sq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            float4 rv = rr4[i];
            float4 svj = sv[j];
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
            rr4[i] = rv;
            sv[j] = rv;
            sq2 += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
        }
    }
    float rstd2 = rsqrtf(bsum(sq2, smem_sq2) / (float)D + pre_eps);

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
        (void)amax; (void)s_inv_gs; (void)bmax;
        inv_gs = 1.0f / static_scale;
        if (tid == 0) row_scales[row] = static_scale;
    } else {
        amax = bmax(amax, smem_max);
        if (tid == 0) {
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
        inv_gs = s_inv_gs;
    }
    const int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < ITERS; ++j) {
        int i = tid + j * THREADS;
        if (i < D4) {
            int grp = i >> 2;
            float4 fv = make_float4(sv[j].x * inv_gs, sv[j].y * inv_gs, sv[j].z * inv_gs, sv[j].w * inv_gs);
            float lm = fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w)));
            lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 1));
            lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, 2));
            uint8_t s_byte = f32_to_ue4m3(lm * (1.0f / 6.0f));
            float s_val = ue4m3_to_f32_dev(s_byte);
            float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;
            uint16_t p16 = (uint16_t)f32x2_to_e2m1x2(fv.x * inv_s, fv.y * inv_s)
                         | ((uint16_t)f32x2_to_e2m1x2(fv.z * inv_s, fv.w * inv_s) << 8);
            uint32_t pair_hi = (uint32_t)__shfl_down_sync(0xffffffffu, (uint32_t)p16, 1);
            int kk = grp >> 2, tt = grp & 3;
            if ((sub4 & 1) == 0) {
                uint32_t q32 = (uint32_t)p16 | (pair_hi << 16);
                uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(x_q + ((size_t)tb * K64 + kk) * 32 + g * 4);
                xq_u32[(tt & 1) * 4 + (sub4 >> 1) * 2 + (tt >> 1)] = q32;
            }
            if (sub4 == 0) reinterpret_cast<uint8_t*>(x_s + ((size_t)tb * K64 + kk) * 8 + g)[tt] = s_byte;
        }
    }
}

// SUPER-FUSED 512-thread Register+Smem: Split-K4 reduce + post_norm_add + pre_norm + NVFP4 quant!
// ZERO ws_sub read/write, ZERO tmp_n read/write, ZERO splitk_reduce launch!
template <bool STATIC_SCALE>
__launch_bounds__(512)
__global__ void post_norm_add_prenorm_quant_sk4_kernel(
    const float*         __restrict__ sk_partial, // [4, M, D]
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w,
    float*               __restrict__ residual,
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales,
    float                static_scale,
    int                  M,
    int                  D,
    float                post_eps,
    float                pre_eps)
{
    const int row = blockIdx.x;
    const int tb  = row >> 3;
    const int g   = row & 7;
    const int K64 = D >> 6;
    const int tid = threadIdx.x;
    if (row >= M) {
        for (int kk = tid; kk < K64; kk += 512) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }

    const int D4 = D >> 2; // 1664 for D=6656
    const size_t stride4 = ((size_t)M * D) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(sk_partial) + ((size_t)row * D >> 2);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);

    __shared__ float4 sn[1664]; // 26.6 KB
    __shared__ float smem[16];
    __shared__ float s_inv_gs;

    float4 sv[4];
    float sq1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 a = p4[i];
            float4 b = p4[stride4 + i];
            float4 c = p4[2 * stride4 + i];
            float4 d = p4[3 * stride4 + i];
            float4 s = make_float4(a.x+b.x+c.x+d.x, a.y+b.y+c.y+d.y, a.z+b.z+c.z+d.z, a.w+b.w+c.w+d.w);
            sv[j] = s;
            sq1 += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        }
    }
    float rstd1 = rsqrtf(block_sum_512(sq1, smem) / (float)D + post_eps);

    float sq2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 rv = rr4[i];
            int k = i * 4;
            rv.x += sv[j].x * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 0)));
            rv.y += sv[j].y * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
            rv.z += sv[j].z * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 2)));
            rv.w += sv[j].w * rstd1 * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
            rr4[i] = rv;
            sv[j] = rv;
            sq2 += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
        }
    }
    float rstd2 = rsqrtf(block_sum_512(sq2, smem) / (float)D + pre_eps);

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 0))),
                sv[j].y * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 1))),
                sv[j].z * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 2))),
                sv[j].w * rstd2 * (1.0f + __bfloat162float(__ldg(pre_w + k + 3))));
            sn[i] = nv;
            if constexpr (!STATIC_SCALE)
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    if constexpr (STATIC_SCALE) {
        if (tid == 0) { s_inv_gs = 1.0f / static_scale; row_scales[row] = static_scale; }
        __syncthreads();
    } else {
        amax = block_max_512(amax, smem);
        if (tid == 0) {
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
    }
    quant_vec_16_to_nvfp4(sn, K64, s_inv_gs, tb, g, x_q, x_s);
}

__launch_bounds__(512)
__global__ void post_norm_add_sk4_kernel(
    const float*         __restrict__ sk_partial,
    const __nv_bfloat16* __restrict__ post_w,
    float*               __restrict__ residual,
    int                  M,
    int                  D,
    float                post_eps)
{
    const int row = blockIdx.x, tid = threadIdx.x;
    const int D4 = D >> 2;
    const size_t stride4 = ((size_t)M * D) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(sk_partial) + ((size_t)row * D >> 2);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);
    __shared__ float smem[16];
    float4 sv[4];
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 a = p4[i], b = p4[stride4 + i], c = p4[2 * stride4 + i], d = p4[3 * stride4 + i];
            float4 s = make_float4(a.x+b.x+c.x+d.x, a.y+b.y+c.y+d.y, a.z+b.z+c.z+d.z, a.w+b.w+c.w+d.w);
            sv[j] = s;
            sq += s.x*s.x + s.y*s.y + s.z*s.z + s.w*s.w;
        }
    }
    float rstd = rsqrtf(block_sum_512(sq, smem) / (float)D + post_eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            float4 rv = rr4[i];
            int k = i * 4;
            rv.x += sv[j].x * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 0)));
            rv.y += sv[j].y * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 1)));
            rv.z += sv[j].z * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 2)));
            rv.w += sv[j].w * rstd * (1.0f + __bfloat162float(__ldg(post_w + k + 3)));
            rr4[i] = rv;
        }
    }
}

template <bool CENTERED>
__launch_bounds__(512)
__global__ void rmsnorm_quant_512_kernel(
    const float*         __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales,
    int                  M,
    int                  D,
    float                eps)
{
    const int row = blockIdx.x, tb = row >> 3, g = row & 7, K64 = D >> 6, tid = threadIdx.x;
    if (row >= M) {
        for (int kk = tid; kk < K64; kk += 512) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }
    const int D4 = D >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * D);
    __shared__ float4 sn[1664];
    __shared__ float smem[16];
    __shared__ float s_inv_gs;
    float4 sv[4]; float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) { float4 v = xr4[i]; sv[j] = v; sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w; }
    }
    float rstd = rsqrtf(block_sum_512(sq, smem) / (float)D + eps);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            int k = i * 4;
            float w0 = __bfloat162float(__ldg(w + k + 0)), w1 = __bfloat162float(__ldg(w + k + 1));
            float w2 = __bfloat162float(__ldg(w + k + 2)), w3 = __bfloat162float(__ldg(w + k + 3));
            if constexpr (CENTERED) { w0 += 1.0f; w1 += 1.0f; w2 += 1.0f; w3 += 1.0f; }
            float4 nv = make_float4(sv[j].x * rstd * w0, sv[j].y * rstd * w1, sv[j].z * rstd * w2, sv[j].w * rstd * w3);
            sn[i] = nv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    amax = block_max_512(amax, smem);
    if (tid == 0) {
        float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
        s_inv_gs = 1.0f / gs;
        row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
    }
    __syncthreads();
    quant_vec_16_to_nvfp4(sn, K64, s_inv_gs, tb, g, x_q, x_s);
}

// SUPER-FUSED: post_norm_add + pre_norm + NVFP4 activation quant in ONE launch (eliminates ws_n write+read!)
__launch_bounds__(256)
__global__ void post_norm_add_prenorm_quant_kernel(
    const float*         __restrict__ sub,
    const __nv_bfloat16* __restrict__ post_w,
    const __nv_bfloat16* __restrict__ pre_w,
    float*               __restrict__ residual,
    float*               __restrict__ tmp_n,       // [M, D] scratch (in L2!) or nullptr when not needed
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales,
    float                static_scale,
    int                  M,
    int                  D,
    float                post_eps,
    float                pre_eps)
{
    const int row = blockIdx.x;
    const int tb  = row >> 3;
    const int g   = row & 7;
    const int K64 = D >> 6;
    const int tid = threadIdx.x;
    if (row >= M) {
        for (int kk = tid; kk < K64; kk += 256) {
            x_s[((size_t)tb * K64 + kk) * 8 + g] = 0u;
            for (int t = 0; t < 4; ++t) x_q[((size_t)tb * K64 + kk) * 32 + g * 4 + t] = make_uint2(0u, 0u);
        }
        if (tid == 0) row_scales[row] = 0.0f;
        return;
    }
    const float4* sr4 = reinterpret_cast<const float4*>(sub + (size_t)row * D);
    float4* rr4 = reinterpret_cast<float4*>(residual + (size_t)row * D);
    float4* nr4 = reinterpret_cast<float4*>(tmp_n + (size_t)row * D);
    const int D4 = D >> 2;
    __shared__ float smem[8];
    __shared__ float s_inv_gs;

    float sq1 = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 v = sr4[i];
        sq1 += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    }
    float rstd1 = rsqrtf(block_sum_256(sq1, smem) / (float)D + post_eps);

    float sq2 = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 sv = sr4[i], rv = rr4[i];
        int k = i * 4;
        rv.x += sv.x * rstd1 * (1.0f + __bfloat162float(post_w[k+0]));
        rv.y += sv.y * rstd1 * (1.0f + __bfloat162float(post_w[k+1]));
        rv.z += sv.z * rstd1 * (1.0f + __bfloat162float(post_w[k+2]));
        rv.w += sv.w * rstd1 * (1.0f + __bfloat162float(post_w[k+3]));
        rr4[i] = rv;
        sq2 += rv.x*rv.x + rv.y*rv.y + rv.z*rv.z + rv.w*rv.w;
    }
    float rstd2 = rsqrtf(block_sum_256(sq2, smem) / (float)D + pre_eps);

    float amax = 0.0f;
    for (int i = tid; i < D4; i += 256) {
        float4 rv = rr4[i];
        int k = i * 4;
        float4 nv = make_float4(
            rv.x * rstd2 * (1.0f + __bfloat162float(pre_w[k+0])),
            rv.y * rstd2 * (1.0f + __bfloat162float(pre_w[k+1])),
            rv.z * rstd2 * (1.0f + __bfloat162float(pre_w[k+2])),
            rv.w * rstd2 * (1.0f + __bfloat162float(pre_w[k+3])));
        nr4[i] = nv;
        if (static_scale <= 0.0f)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
    }
    if (static_scale > 0.0f) {
        if (tid == 0) { s_inv_gs = 1.0f / static_scale; row_scales[row] = static_scale; }
        __syncthreads();
    } else {
        amax = block_max_256(amax, smem);
        if (tid == 0) {
            float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
            s_inv_gs = 1.0f / gs;
            row_scales[row] = (amax > 0.0f) ? gs : 0.0f;
        }
        __syncthreads();
    }
    quant_vec_16_to_nvfp4(nr4, K64, s_inv_gs, tb, g, x_q, x_s);
}

__global__ void logit_softcap_kernel(float* __restrict__ logits, size_t n, float mult_over_cap, float cap) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] * mult_over_cap);
}

__global__ void swiglu_f32_kernel(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float x = g[i]; out[i] = (x / (1.0f + __expf(-x))) * u[i]; }
}
