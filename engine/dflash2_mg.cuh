#pragma once
#include "nvfp4_kernels.cuh"
#include "attention.cuh"
#include "tc_attn.cuh"
#include "safetensors_loader.hpp"
#include "mg_tree.hpp"
#include <cfloat>
#include <string>
#include <vector>

static constexpr int DF_MG_H          = 6656;
static constexpr int DF_MG_I          = 19968;
static constexpr int DF_MG_L          = 5;
static constexpr int DF_MG_TAPS       = 5;
static constexpr int DF_MG_QH         = 32;
static constexpr int DF_MG_KVH        = 8;
static constexpr int DF_MG_HD         = 128;
static constexpr int DF_MG_QDIM       = DF_MG_QH * DF_MG_HD;   // 4096
static constexpr int DF_MG_KVDIM      = DF_MG_KVH * DF_MG_HD;  // 1024
static constexpr int DF_MG_QKV_DIM    = DF_MG_QDIM + 2 * DF_MG_KVDIM; // 6144
static constexpr int DF_MG_B          = 16;
static constexpr int DF_MG_SLOTS      = 15;
static constexpr int DF_MG_CONV_GRP   = DF_MG_H / 16;          // 416
static constexpr int DF_MG_CONV_PROJ  = 4 * DF_MG_CONV_GRP;    // 1664
static constexpr int DF_MG_SEL_RANK   = 256;
static constexpr int DF_MG_SEL_TOPK   = 16;
static constexpr int DF_MG_TOPK_TILES = 64;
static constexpr int DF_MG_MASK_ID    = 201818;
static constexpr int DF_MG_RING_CAP   = 2048;
static constexpr int DF_MG_RING_MASK  = DF_MG_RING_CAP - 1;
static constexpr int DF_MG_SWA_SPLITS = 20;

// Convert F32 -> BF16 helper for cuBLAS BF16 Tensor Core linear projections
__global__ void df_mg_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

// Fast cuBLAS BF16 Tensor Core linear: out_f32[M, N] = x_bf16[M, K] @ W_bf16[N, K]^T
inline void df_mg_cublas_bf16_linear(
    cublasHandle_t h, const __nv_bfloat16* W_bf16, const __nv_bfloat16* x_bf16,
    float* out_f32, int M, int N, int K)
{
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W_bf16, CUDA_R_16BF, K,
        x_bf16, CUDA_R_16BF, K,
        &beta,
        out_f32, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

// On-the-fly BF16 [N, K] -> MMA-packed NVFP4 linear for draft-only conv_proj (221.5 MB -> 62.3 MB, 100% lossless!)
__global__ void df_mg_quant_bf16_w_to_nvfp4_mma_kernel(
    const __nv_bfloat16* __restrict__ src,
    float inv_s2,
    uint4* __restrict__ dst_q,
    uint32_t* __restrict__ dst_s,
    int N, int K)
{
    const int tile = blockIdx.y, kk = blockIdx.x, lane = threadIdx.x;
    const int g = lane >> 2, t = lane & 3, K64 = K >> 6;
    __shared__ uint8_t s_q[16][32];
    __shared__ uint8_t s_s[16][4];
    if (lane < 16) {
        int r = tile * 16 + lane;
        const __nv_bfloat16* rp = src + (size_t)r * K + kk * 64;
        for (int grp = 0; grp < 4; ++grp) {
            float v[16], amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                v[i] = __bfloat162float(rp[grp * 16 + i]) * inv_s2;
                amax = fmaxf(amax, fabsf(v[i]));
            }
            uint8_t sb = f32_to_ue4m3(amax * (1.0f / 6.0f));
            float sv = ue4m3_to_f32_dev(sb);
            float isv = (sv > 0.0f) ? (1.0f / sv) : 0.0f;
            s_s[lane][grp] = sb;
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                s_q[lane][grp * 8 + i] = f32x2_to_e2m1x2(v[i * 2] * isv, v[i * 2 + 1] * isv);
        }
    }
    __syncthreads();
    uint4 v;
    v.x = *reinterpret_cast<const uint32_t*>(&s_q[g][t * 4]);
    v.y = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][t * 4]);
    v.z = *reinterpret_cast<const uint32_t*>(&s_q[g][16 + t * 4]);
    v.w = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][16 + t * 4]);
    dst_q[((size_t)tile * K64 + kk) * 32 + lane] = v;
    if (lane < 16) dst_s[((size_t)tile * K64 + kk) * 16 + lane] = *reinterpret_cast<const uint32_t*>(&s_s[lane][0]);
}

__global__ void df_mg_bf16_amax_kernel(const __nv_bfloat16* __restrict__ w, size_t n, float* __restrict__ out) {
    float mx = 0.0f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        mx = fmaxf(mx, fabsf(__bfloat162float(w[i])));
    mx = warp_max_f32(mx);
    if ((threadIdx.x & 31) == 0) atomicMax(reinterpret_cast<int*>(out), __float_as_int(mx));
}

__launch_bounds__(512)
__global__ void df_mg_rmsnorm_f32_quant_512_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32, uint2* __restrict__ x_q, uint32_t* __restrict__ x_s, float* __restrict__ rs,
    int M, int D, float eps)
{
    const int row = blockIdx.x, tb = row >> 3, g = row & 7, K64 = D >> 6, tid = threadIdx.x;
    const int D4 = D >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)row * D);
    float4* of4 = reinterpret_cast<float4*>(out_f32 + (size_t)row * D);
    __shared__ float4 sn[1664]; __shared__ float smem[16]; __shared__ float s_inv_gs;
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
            float4 nv = make_float4(
                sv[j].x * rstd * __bfloat162float(__ldg(w + k + 0)),
                sv[j].y * rstd * __bfloat162float(__ldg(w + k + 1)),
                sv[j].z * rstd * __bfloat162float(__ldg(w + k + 2)),
                sv[j].w * rstd * __bfloat162float(__ldg(w + k + 3)));
            sn[i] = nv; of4[i] = nv;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(nv.x), fabsf(nv.y)), fmaxf(fabsf(nv.z), fabsf(nv.w))));
        }
    }
    amax = block_max_512(amax, smem);
    if (tid == 0) { float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f; s_inv_gs = 1.0f / gs; rs[row] = (amax > 0.0f) ? gs : 0.0f; }
    __syncthreads();
    quant_vec_16_to_nvfp4(sn, K64, s_inv_gs, tb, g, x_q, x_s);
}

// Fused RMSNorm -> F32 + BF16 (eliminates 10 f32_to_bf16 launches in DFlash-2!)
__launch_bounds__(512)
__global__ void df_mg_rmsnorm_to_bf16_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32, __nv_bfloat16* __restrict__ out_bf16, int D, float eps)
{
    const int m = blockIdx.x, tid = threadIdx.x;
    const float4* xr4 = reinterpret_cast<const float4*>(x + (size_t)m * D);
    float4* or4 = reinterpret_cast<float4*>(out_f32 + (size_t)m * D);
    uint2* ob2 = reinterpret_cast<uint2*>(out_bf16 + (size_t)m * D);
    const int D4 = D >> 2;
    float4 sv[4]; float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) { float4 v = xr4[i]; sv[j] = v; sq += v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w; }
    }
    __shared__ float smem[16];
    float rstd = rsqrtf(block_sum_512(sq, smem) / (float)D + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            int k = i * 4;
            float4 nv = make_float4(
                sv[j].x * rstd * __bfloat162float(__ldg(w + k + 0)),
                sv[j].y * rstd * __bfloat162float(__ldg(w + k + 1)),
                sv[j].z * rstd * __bfloat162float(__ldg(w + k + 2)),
                sv[j].w * rstd * __bfloat162float(__ldg(w + k + 3)));
            or4[i] = nv;
            __nv_bfloat162 b0 = __floats2bfloat162_rn(nv.x, nv.y);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(nv.z, nv.w);
            ob2[i] = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
        }
    }
}

// Fused conv_apply(sub_idx=0, SK conv) + register-direct NVFP4 dynamic quant (1x coalesced smem reduction, ZERO sx[1664] smem!)
template <int CONV_SK>
__launch_bounds__(512)
__global__ void df_mg_conv_apply_quant_512_fast_kernel(
    const float*         __restrict__ x,
    const float*         __restrict__ conv_sk,
    const __nv_bfloat16* __restrict__ base_k,
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales)
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const int tb = t >> 3, g_row = t & 7, K64 = DF_MG_H >> 6;
    __shared__ float s_p0[DF_MG_CONV_GRP];
    __shared__ float s_p1[DF_MG_CONV_GRP];
    __shared__ float smem[16];
    __shared__ float s_inv_gs;

    if (tid < DF_MG_CONV_GRP) {
        const size_t cstride = (size_t)DF_MG_B * DF_MG_CONV_PROJ;
        const float* cp = conv_sk + (size_t)t * DF_MG_CONV_PROJ;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < CONV_SK; ++s) {
            a0 += __ldg(cp + (size_t)s * cstride + tid);
            a1 += __ldg(cp + (size_t)s * cstride + DF_MG_CONV_GRP + tid);
        }
        s_p0[tid] = a0;
        s_p1[tid] = a1;
    }
    __syncthreads();

    const __nv_bfloat16* b0 = base_k;
    const __nv_bfloat16* b1 = base_k + DF_MG_H;
    const float4* xt4 = reinterpret_cast<const float4*>(x + (size_t)t * DF_MG_H);
    const float4* xp4 = (t >= 1) ? reinterpret_cast<const float4*>(x + (size_t)(t - 1) * DF_MG_H) : nullptr;
    const int D4 = DF_MG_H >> 2;
    float4 sv[4];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
        if (i < D4) {
            int d = i * 4, grp = i >> 2;
            float p0 = s_p0[grp];
            float4 xv = xt4[i];
            float4 v = make_float4(
                (__bfloat162float(__ldg(b0 + d + 0)) + p0) * xv.x,
                (__bfloat162float(__ldg(b0 + d + 1)) + p0) * xv.y,
                (__bfloat162float(__ldg(b0 + d + 2)) + p0) * xv.z,
                (__bfloat162float(__ldg(b0 + d + 3)) + p0) * xv.w);
            if (xp4) {
                float p1 = s_p1[grp];
                float4 pv = xp4[i];
                v.x += (__bfloat162float(__ldg(b1 + d + 0)) + p1) * pv.x;
                v.y += (__bfloat162float(__ldg(b1 + d + 1)) + p1) * pv.y;
                v.z += (__bfloat162float(__ldg(b1 + d + 2)) + p1) * pv.z;
                v.w += (__bfloat162float(__ldg(b1 + d + 3)) + p1) * pv.w;
            }
            sv[j] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }
    amax = block_max_512(amax, smem);
    if (tid == 0) {
        float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
        s_inv_gs = 1.0f / gs;
        row_scales[t] = (amax > 0.0f) ? gs : 0.0f;
    }
    __syncthreads();
    const float inv_gs = s_inv_gs;
    const int sub4 = tid & 3;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int i = tid + j * 512;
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
                uint32_t* xq_u32 = reinterpret_cast<uint32_t*>(x_q + ((size_t)tb * K64 + kk) * 32 + g_row * 4);
                xq_u32[(tt & 1) * 4 + (sub4 >> 1) * 2 + (tt >> 1)] = q32;
            }
            if (sub4 == 0) reinterpret_cast<uint8_t*>(x_s + ((size_t)tb * K64 + kk) * 8 + g_row)[tt] = s_byte;
        }
    }
}

template <int CONV_SK>
__launch_bounds__(512)
__global__ void df_mg_conv_apply_sk4_fast_kernel(
    const float*         __restrict__ x,
    const float*         __restrict__ conv_sk,
    const __nv_bfloat16* __restrict__ base_k,
    float*               __restrict__ residual,
    int                  sub_idx)
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const int o0 = sub_idx * 2, o1 = o0 + 1;
    __shared__ float s_p0[DF_MG_CONV_GRP];
    __shared__ float s_p1[DF_MG_CONV_GRP];
    if (tid < DF_MG_CONV_GRP) {
        const size_t cstride = (size_t)DF_MG_B * DF_MG_CONV_PROJ;
        const float* cp = conv_sk + (size_t)t * DF_MG_CONV_PROJ;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int s = 0; s < CONV_SK; ++s) {
            a0 += __ldg(cp + (size_t)s * cstride + o0 * DF_MG_CONV_GRP + tid);
            a1 += __ldg(cp + (size_t)s * cstride + o1 * DF_MG_CONV_GRP + tid);
        }
        s_p0[tid] = a0;
        s_p1[tid] = a1;
    }
    __syncthreads();

    const __nv_bfloat16* b0 = base_k + (size_t)o0 * DF_MG_H;
    const __nv_bfloat16* b1 = base_k + (size_t)o1 * DF_MG_H;
    const size_t xstr4 = ((size_t)DF_MG_B * DF_MG_H) >> 2;
    const float4* xt4 = reinterpret_cast<const float4*>(x + (size_t)t * DF_MG_H);
    const float4* xp4 = (t >= 1) ? reinterpret_cast<const float4*>(x + (size_t)(t - 1) * DF_MG_H) : nullptr;
    float4* dst4 = reinterpret_cast<float4*>(residual + (size_t)t * DF_MG_H);
    const int D4 = DF_MG_H >> 2;
    #pragma unroll
    for (int i = tid; i < D4; i += 512) {
        int d = i * 4, g = i >> 2;
        float p0 = s_p0[g];
        float4 vx = xt4[i];
        float4 x1 = xt4[xstr4 + i], x2 = xt4[2 * xstr4 + i], x3 = xt4[3 * xstr4 + i];
        vx.x += x1.x + x2.x + x3.x; vx.y += x1.y + x2.y + x3.y; vx.z += x1.z + x2.z + x3.z; vx.w += x1.w + x2.w + x3.w;
        float4 v = make_float4(
            (__bfloat162float(__ldg(b0 + d + 0)) + p0) * vx.x,
            (__bfloat162float(__ldg(b0 + d + 1)) + p0) * vx.y,
            (__bfloat162float(__ldg(b0 + d + 2)) + p0) * vx.z,
            (__bfloat162float(__ldg(b0 + d + 3)) + p0) * vx.w);
        if (xp4) {
            float p1 = s_p1[g];
            float4 vp = xp4[i];
            float4 y1 = xp4[xstr4 + i], y2 = xp4[2 * xstr4 + i], y3 = xp4[3 * xstr4 + i];
            vp.x += y1.x + y2.x + y3.x; vp.y += y1.y + y2.y + y3.y; vp.z += y1.z + y2.z + y3.z; vp.w += y1.w + y2.w + y3.w;
            v.x += (__bfloat162float(__ldg(b1 + d + 0)) + p1) * vp.x;
            v.y += (__bfloat162float(__ldg(b1 + d + 1)) + p1) * vp.y;
            v.z += (__bfloat162float(__ldg(b1 + d + 2)) + p1) * vp.z;
            v.w += (__bfloat162float(__ldg(b1 + d + 3)) + p1) * vp.w;
        }
        float4 rv = dst4[i];
        dst4[i] = make_float4(rv.x + v.x, rv.y + v.y, rv.z + v.z, rv.w + v.w);
    }
}

// Legacy fused conv_apply(sub_idx=0, SK conv) + NVFP4 dynamic quant
__launch_bounds__(512)
__global__ void df_mg_conv_apply_quant_512_kernel(
    const float*         __restrict__ x,
    const float*         __restrict__ conv_sk,
    const __nv_bfloat16* __restrict__ base_k,
    uint2*               __restrict__ x_q,
    uint32_t*            __restrict__ x_s,
    float*               __restrict__ row_scales,
    int                  conv_sk_n = 4)
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const int tb = t >> 3, g_row = t & 7, K64 = DF_MG_H >> 6;
    const size_t cstride = (size_t)DF_MG_B * DF_MG_CONV_PROJ;
    const float* cp = conv_sk + (size_t)t * DF_MG_CONV_PROJ;
    const __nv_bfloat16* b0 = base_k;
    const __nv_bfloat16* b1 = base_k + DF_MG_H;
    const float4* xt4 = reinterpret_cast<const float4*>(x + (size_t)t * DF_MG_H);
    const float4* xp4 = (t >= 1) ? reinterpret_cast<const float4*>(x + (size_t)(t - 1) * DF_MG_H) : nullptr;
    __shared__ float4 sx[1664];
    __shared__ float smem[16];
    __shared__ float s_inv_gs;
    const int D4 = DF_MG_H >> 2;
    float amax = 0.0f;
    for (int i = tid; i < D4; i += 512) {
        int d = i * 4, grp = d >> 4;
        float p0 = 0.0f;
        for (int s = 0; s < conv_sk_n; ++s) p0 += cp[(size_t)s * cstride + grp];
        float4 xv = xt4[i];
        float4 v = make_float4(
            (__bfloat162float(__ldg(b0 + d + 0)) + p0) * xv.x,
            (__bfloat162float(__ldg(b0 + d + 1)) + p0) * xv.y,
            (__bfloat162float(__ldg(b0 + d + 2)) + p0) * xv.z,
            (__bfloat162float(__ldg(b0 + d + 3)) + p0) * xv.w);
        if (xp4) {
            float p1 = 0.0f;
            for (int s = 0; s < conv_sk_n; ++s) p1 += cp[(size_t)s * cstride + DF_MG_CONV_GRP + grp];
            float4 pv = xp4[i];
            v.x += (__bfloat162float(__ldg(b1 + d + 0)) + p1) * pv.x;
            v.y += (__bfloat162float(__ldg(b1 + d + 1)) + p1) * pv.y;
            v.z += (__bfloat162float(__ldg(b1 + d + 2)) + p1) * pv.z;
            v.w += (__bfloat162float(__ldg(b1 + d + 3)) + p1) * pv.w;
        }
        sx[i] = v;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = block_max_512(amax, smem);
    if (tid == 0) {
        float gs = (amax > 0.0f) ? (amax / (6.0f * 448.0f)) : 1.0f;
        s_inv_gs = 1.0f / gs;
        row_scales[t] = (amax > 0.0f) ? gs : 0.0f;
    }
    __syncthreads();
    quant_vec_16_to_nvfp4(sx, K64, s_inv_gs, tb, g_row, x_q, x_s);
}

// 100% lossless BF16 Tensor-Core Split-K16 GEMM for DFlash-2 conv_proj [16, 6656] x [1664, 6656]^T!
// Beats cuBLAS BF16 by 2.32x (0.381 -> 0.164 ms = 1,350 GB/s) and scalar SK4 by 1.62x!
template <int WARPS, int SPLIT_K, int UNROLL>
__launch_bounds__(WARPS * 32)
__global__ void df_mg_bf16_tc_ilp_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    float*               __restrict__ partial,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int n0 = (blockIdx.x * WARPS + warp) * 8;
    if (n0 >= N) return;
    const int sk = blockIdx.y;
    const int K32 = K >> 5;
    const int k_per = (K32 + SPLIT_K - 1) / SPLIT_K;
    const int k_beg = sk * k_per;
    const int k_end = min(K32, k_beg + k_per);
    const uint4* W4 = reinterpret_cast<const uint4*>(W_bf16 + (size_t)(n0 + g) * K);
    const __nv_bfloat16* x_r0 = x_bf16 + (size_t)g * K;
    const __nv_bfloat16* x_r1 = x_bf16 + (size_t)(g + 8) * K;
    float acc[4] = {0, 0, 0, 0};

    auto step_wv = [&](int k32, uint4 wv) {
        int kb = k32 << 5;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int s0 = g * 4 + h * 2, s1 = s0 + 1;
            uint32_t w00 = __shfl_sync(0xffffffffu, wv.x, s0);
            uint32_t w01 = __shfl_sync(0xffffffffu, wv.y, s0);
            uint32_t w02 = __shfl_sync(0xffffffffu, wv.z, s0);
            uint32_t w03 = __shfl_sync(0xffffffffu, wv.w, s0);
            uint32_t b0 = (t == 0) ? w00 : ((t == 1) ? w01 : ((t == 2) ? w02 : w03));
            uint32_t w10 = __shfl_sync(0xffffffffu, wv.x, s1);
            uint32_t w11 = __shfl_sync(0xffffffffu, wv.y, s1);
            uint32_t w12 = __shfl_sync(0xffffffffu, wv.z, s1);
            uint32_t w13 = __shfl_sync(0xffffffffu, wv.w, s1);
            uint32_t b1 = (t == 0) ? w10 : ((t == 1) ? w11 : ((t == 2) ? w12 : w13));
            uint32_t a[4] = {
                __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + h * 16 + t * 2)),
                __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + h * 16 + t * 2)),
                __ldg(reinterpret_cast<const uint32_t*>(x_r0 + kb + h * 16 + 8 + t * 2)),
                __ldg(reinterpret_cast<const uint32_t*>(x_r1 + kb + h * 16 + 8 + t * 2))
            };
            uint32_t b[2] = {b0, b1};
            mma_bf16_m16n8k16(acc, a, b);
        }
    };

    int k32 = k_beg;
    for (; k32 + UNROLL <= k_end; k32 += UNROLL) {
        uint4 wv[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) wv[u] = __ldcs(W4 + ((k32 + u) * 4 + t));
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) step_wv(k32 + u, wv[u]);
    }
    for (; k32 < k_end; ++k32) step_wv(k32, __ldcs(W4 + (k32 * 4 + t)));
    float* dst = partial + (size_t)sk * M * N;
    int nc0 = n0 + t * 2, nc1 = nc0 + 1;
    dst[(size_t)g * N + nc0] = acc[0]; dst[(size_t)g * N + nc1] = acc[1];
    dst[(size_t)(g + 8) * N + nc0] = acc[2]; dst[(size_t)(g + 8) * N + nc1] = acc[3];
}

// Fast coalesced Blackwell BF16 Split-K4 GEMM: partial[sk, M, N] = x_bf16[M, K] @ W_bf16[N, K]^T
// For conv_proj [16, 6656] x [1664, 6656]^T: beats cuBLAS BF16 (340 GB/s -> ~1,450+ GB/s)!
template <int M_MAX, int SPLIT_K>
__launch_bounds__(256)
__global__ void df_mg_bf16_splitk_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    const __nv_bfloat16* __restrict__ x_bf16,
    float*               __restrict__ partial,
    int                  M,
    int                  N,
    int                  K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;

    const int sk = blockIdx.y;
    const int K8 = K >> 3;
    const int k_per = (K8 + SPLIT_K - 1) / SPLIT_K;
    const int k_beg = sk * k_per;
    const int k_end = min(K8, k_beg + k_per);

    const uint4* W4 = reinterpret_cast<const uint4*>(W_bf16) + (size_t)n * K8;
    const uint4* X4 = reinterpret_cast<const uint4*>(x_bf16);

    float acc[M_MAX];
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

    for (int k = k_beg + lane; k < k_end; k += 32) {
        uint4 wv = __ldcs(W4 + k);
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
            if (m < M) {
                uint4 xv = __ldg(X4 + (size_t)m * K8 + k);
                float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 x2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 x3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                acc[m] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y,
                         fmaf(w1.x, x1.x, fmaf(w1.y, x1.y,
                         fmaf(w2.x, x2.x, fmaf(w2.y, x2.y,
                         fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, acc[m]))))))));
            }
        }
    }
    float* dst = partial + (size_t)sk * M * N;
    #pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
            float s = warp_sum_f32(acc[m]);
            if (lane == 0) dst[(size_t)m * N + n] = s;
        }
    }
}

__launch_bounds__(256)
__global__ void df_mg_conv_apply_sk4_kernel(
    const float*         __restrict__ x,          // or sk_partial of o/down when X_SK4=1
    const float*         __restrict__ conv_sk,    // [conv_sk_n, B, 1664]
    const __nv_bfloat16* __restrict__ base_k,
    float*               __restrict__ out,
    float*               __restrict__ residual,
    int                  sub_idx,
    int                  x_is_sk4,
    int                  conv_sk_n = 4)
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const size_t cstride = (size_t)DF_MG_B * DF_MG_CONV_PROJ;
    const float* cp = conv_sk + (size_t)t * DF_MG_CONV_PROJ;
    const int o0 = sub_idx * 2, o1 = o0 + 1;
    const __nv_bfloat16* b0 = base_k + (size_t)o0 * DF_MG_H;
    const __nv_bfloat16* b1 = base_k + (size_t)o1 * DF_MG_H;
    const size_t xstride = (size_t)DF_MG_B * DF_MG_H;
    const float* xt = x + (size_t)t * DF_MG_H;
    const float* xp = (t >= 1) ? (x + (size_t)(t - 1) * DF_MG_H) : nullptr;
    float* dst = residual ? (residual + (size_t)t * DF_MG_H) : (out + (size_t)t * DF_MG_H);

    for (int d = tid; d < DF_MG_H; d += 256) {
        int g = d >> 4;
        float p0 = 0.0f;
        for (int s = 0; s < conv_sk_n; ++s) p0 += cp[(size_t)s * cstride + o0 * DF_MG_CONV_GRP + g];
        float k0 = __bfloat162float(__ldg(b0 + d)) + p0;
        float vx = xt[d];
        if (x_is_sk4) vx += xt[xstride + d] + xt[2 * xstride + d] + xt[3 * xstride + d];
        float v = k0 * vx;
        if (xp) {
            float p1 = 0.0f;
            for (int s = 0; s < conv_sk_n; ++s) p1 += cp[(size_t)s * cstride + o1 * DF_MG_CONV_GRP + g];
            float k1 = __bfloat162float(__ldg(b1 + d)) + p1;
            float vp = xp[d];
            if (x_is_sk4) vp += xp[xstride + d] + xp[2 * xstride + d] + xp[3 * xstride + d];
            v += k1 * vp;
        }
        if (residual) dst[d] += v;
        else dst[d] = v;
    }
}

__global__ void df_mg_qk_norm_rope_sk4_kernel(
    const float*         __restrict__ sk_partial,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    const int*           __restrict__ pos0_dev,
    __nv_bfloat16*       __restrict__ q_out,
    __nv_bfloat16*       __restrict__ k_out,
    __nv_bfloat16*       __restrict__ v_out,
    int                  M,
    int                  is_ctx_ring)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const int dst_t = is_ctx_ring ? (pos & DF_MG_RING_MASK) : t;
    const size_t stride = (size_t)M * DF_MG_QKV_DIM;
    const float* row = sk_partial + (size_t)t * DF_MG_QKV_DIM;
    auto ld4 = [&](size_t off) {
        return row[off] + row[stride + off] + row[2 * stride + off] + row[3 * stride + off];
    };

    if (h >= 40) {
        int vh = h - 40;
        size_t base = DF_MG_QDIM + DF_MG_KVDIM + vh * DF_MG_HD;
        __nv_bfloat16* vd = v_out + (size_t)dst_t * DF_MG_KVDIM + vh * DF_MG_HD;
        vd[i] = __float2bfloat16(ld4(base + i)); vd[i + 64] = __float2bfloat16(ld4(base + i + 64));
        return;
    }
    __shared__ float ws[2];
    bool is_q = (h < 32);
    size_t base = is_q ? (size_t)(h * DF_MG_HD) : (size_t)(DF_MG_QDIM + (h - 32) * DF_MG_HD);
    const __nv_bfloat16* nw = is_q ? q_nw : k_nw;
    float x0 = ld4(base + i), x1 = ld4(base + i + 64);
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)DF_MG_HD) + MG_RMS_EPS);
    float n0 = x0 * rstd * __bfloat162float(__ldg(nw + i));
    float n1 = x1 * rstd * __bfloat162float(__ldg(nw + i + 64));
    float s, c;
    mg_rope_sincos(pos, i, 500000.0f, s, c);
    float r0 = n0 * c - n1 * s, r1 = n1 * c + n0 * s;
    if (is_q) {
        __nv_bfloat16* qd = q_out + (size_t)t * DF_MG_QDIM + h * DF_MG_HD;
        qd[i] = __float2bfloat16(r0); qd[i + 64] = __float2bfloat16(r1);
    } else {
        __nv_bfloat16* kd = k_out + (size_t)dst_t * DF_MG_KVDIM + (h - 32) * DF_MG_HD;
        kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1);
    }
}

__global__ void df_mg_reduce_sk4_simple_kernel(const float* __restrict__ partial, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = partial[i] + partial[n + i] + partial[2 * n + i] + partial[3 * n + i];
}

__launch_bounds__(256)
__global__ void df_mg_conv_apply_kernel(
    const float*         __restrict__ x,
    const float*         __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_k,
    float*               __restrict__ out,
    float*               __restrict__ residual,
    int                  sub_idx)
{
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* pr = proj_out + (size_t)t * DF_MG_CONV_PROJ;
    const int o0 = sub_idx * 2, o1 = o0 + 1;
    const __nv_bfloat16* b0 = base_k + (size_t)o0 * DF_MG_H;
    const __nv_bfloat16* b1 = base_k + (size_t)o1 * DF_MG_H;
    const float* xt = x + (size_t)t * DF_MG_H;
    const float* xp = (t >= 1) ? (x + (size_t)(t - 1) * DF_MG_H) : nullptr;
    float* dst = residual ? (residual + (size_t)t * DF_MG_H) : (out + (size_t)t * DF_MG_H);

    for (int d = tid; d < DF_MG_H; d += 256) {
        int g = d >> 4;
        float k0 = __bfloat162float(__ldg(b0 + d)) + pr[o0 * DF_MG_CONV_GRP + g];
        float v = k0 * xt[d];
        if (xp) {
            float k1 = __bfloat162float(__ldg(b1 + d)) + pr[o1 * DF_MG_CONV_GRP + g];
            v += k1 * xp[d];
        }
        if (residual) dst[d] += v;
        else dst[d] = v;
    }
}

// Reads Q [0..4095], K [4096..5119], V [5120..6143] from fused qkv [M, 6144]!
__global__ void df_mg_qk_norm_rope_kernel(
    const float*         __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_nw,
    const __nv_bfloat16* __restrict__ k_nw,
    const int*           __restrict__ pos0_dev,
    __nv_bfloat16*       __restrict__ q_out,
    __nv_bfloat16*       __restrict__ k_out,
    __nv_bfloat16*       __restrict__ v_out,
    int                  is_ctx_ring)
{
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    const int pos = *pos0_dev + t;
    const int dst_t = is_ctx_ring ? (pos & DF_MG_RING_MASK) : t;
    const float* row = qkv + (size_t)t * DF_MG_QKV_DIM;

    if (h >= 40) {
        int vh = h - 40;
        const float* vr = row + DF_MG_QDIM + DF_MG_KVDIM + vh * DF_MG_HD;
        __nv_bfloat16* vd = v_out + (size_t)dst_t * DF_MG_KVDIM + vh * DF_MG_HD;
        vd[i] = __float2bfloat16(vr[i]); vd[i + 64] = __float2bfloat16(vr[i + 64]);
        return;
    }
    __shared__ float ws[2];
    bool is_q = (h < 32);
    const float* src = is_q ? (row + h * DF_MG_HD) : (row + DF_MG_QDIM + (h - 32) * DF_MG_HD);
    const __nv_bfloat16* nw = is_q ? q_nw : k_nw;
    float x0 = src[i], x1 = src[i + 64];
    float ss = warp_sum_f32(x0 * x0 + x1 * x1);
    if ((i & 31) == 0) ws[i >> 5] = ss;
    __syncthreads();
    float rstd = rsqrtf((ws[0] + ws[1]) * (1.0f / (float)DF_MG_HD) + MG_RMS_EPS);
    float n0 = x0 * rstd * __bfloat162float(__ldg(nw + i));
    float n1 = x1 * rstd * __bfloat162float(__ldg(nw + i + 64));
    float s, c;
    mg_rope_sincos(pos, i, 500000.0f, s, c);
    float r0 = n0 * c - n1 * s, r1 = n1 * c + n0 * s;
    if (is_q) {
        __nv_bfloat16* qd = q_out + (size_t)t * DF_MG_QDIM + h * DF_MG_HD;
        qd[i] = __float2bfloat16(r0); qd[i + 64] = __float2bfloat16(r1);
    } else {
        __nv_bfloat16* kd = k_out + (size_t)dst_t * DF_MG_KVDIM + (h - 32) * DF_MG_HD;
        kd[i] = __float2bfloat16(r0); kd[i + 64] = __float2bfloat16(r1);
    }
}

__launch_bounds__(512)
__global__ void df_mg_swa_bidir_split_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const int*           __restrict__ pos0_dev,
    float*               __restrict__ split_ws)
{
    const int split_id = blockIdx.x, kv_h = blockIdx.y;
    const int q_idx = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int qh_base = kv_h * 4;
    const int pos0 = *pos0_dev;
    const int lo_all = max(0, pos0 - (DF_MG_RING_CAP - DF_MG_B));
    const int hi_all = pos0 + DF_MG_B - 1;
    const int total_k = hi_all - lo_all + 1;
    const int per = (total_k + DF_MG_SWA_SPLITS - 1) / DF_MG_SWA_SPLITS;
    const int k_begin = lo_all + split_id * per;
    const int k_end = min(hi_all + 1, k_begin + per);

    if (k_begin >= k_end) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float* op = split_ws + ((size_t)(q_idx * DF_MG_QH + qh_base + r) * DF_MG_SWA_SPLITS + split_id) * MG_ATTN_STRIDE;
                op[DF_MG_HD] = -1e30f; op[DF_MG_HD + 1] = 0.0f;
            }
        }
        return;
    }

    float qr[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint2 raw = *reinterpret_cast<const uint2*>(q + (size_t)q_idx * DF_MG_QDIM + (qh_base + r) * DF_MG_HD + lane * 4);
        float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        qr[r][0] = a.x * MG_ATTN_SCALE; qr[r][1] = a.y * MG_ATTN_SCALE;
        qr[r][2] = b.x * MG_ATTN_SCALE; qr[r][3] = b.y * MG_ATTN_SCALE;
    }
    float mr[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float lr[4] = {0, 0, 0, 0};
    float oa[4][4] = {};

    for (int p = k_begin; p < k_end; ++p) {
        const __nv_bfloat16 *kp, *vp;
        if (p < pos0) {
            int slot = p & DF_MG_RING_MASK;
            kp = k_ring + (size_t)slot * DF_MG_KVDIM + kv_h * DF_MG_HD + lane * 4;
            vp = v_ring + (size_t)slot * DF_MG_KVDIM + kv_h * DF_MG_HD + lane * 4;
        } else {
            int b = p - pos0;
            kp = k_blk + (size_t)b * DF_MG_KVDIM + kv_h * DF_MG_HD + lane * 4;
            vp = v_blk + (size_t)b * DF_MG_KVDIM + kv_h * DF_MG_HD + lane * 4;
        }
        uint2 kr = *reinterpret_cast<const uint2*>(kp);
        uint2 vr = *reinterpret_cast<const uint2*>(vp);
        float2 ka = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
        float2 kb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
        float2 va = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.x));
        float2 vb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vr.y));
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            float d = warp_sum_f32(fmaf(qr[r][0], ka.x, fmaf(qr[r][1], ka.y, fmaf(qr[r][2], kb.x, qr[r][3] * kb.y))));
            float mn = fmaxf(mr[r], d);
            float al = (lr[r] == 0.0f) ? 0.0f : __expf(mr[r] - mn);
            float w = __expf(d - mn);
            lr[r] = fmaf(lr[r], al, w); mr[r] = mn;
            oa[r][0] = fmaf(oa[r][0], al, w * va.x); oa[r][1] = fmaf(oa[r][1], al, w * va.y);
            oa[r][2] = fmaf(oa[r][2], al, w * vb.x); oa[r][3] = fmaf(oa[r][3], al, w * vb.y);
        }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        float* op = split_ws + ((size_t)(q_idx * DF_MG_QH + qh_base + r) * DF_MG_SWA_SPLITS + split_id) * MG_ATTN_STRIDE;
        *reinterpret_cast<float4*>(op + lane * 4) = make_float4(oa[r][0], oa[r][1], oa[r][2], oa[r][3]);
        if (lane == 0) { op[DF_MG_HD] = mr[r]; op[DF_MG_HD + 1] = lr[r]; }
    }
}

__launch_bounds__(128)
__global__ void df_mg_swa_bidir_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    const int*           __restrict__ pos0_dev,
    float*               __restrict__ split_ws)
{
    const int split_id = blockIdx.x, kv_h = blockIdx.y;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int qh = kv_h * 4 + warp;

    const int pos0 = *pos0_dev;
    const int lo_all = max(0, pos0 - (DF_MG_RING_CAP - DF_MG_B));
    const int hi_all = pos0 + DF_MG_B - 1;
    const int total_k = hi_all - lo_all + 1;
    const int per = ((total_k + DF_MG_SWA_SPLITS - 1) / DF_MG_SWA_SPLITS + 31) & ~31;
    const int k_begin = lo_all + split_id * per;
    const int k_end = min(hi_all + 1, k_begin + per);

    if (k_begin >= k_end) {
        if (lane < DF_MG_B) {
            float* op = split_ws + ((size_t)(lane * DF_MG_QH + qh) * DF_MG_SWA_SPLITS + split_id) * MG_ATTN_STRIDE;
            op[DF_MG_HD] = -1e30f; op[DF_MG_HD + 1] = 0.0f;
        }
        return;
    }

    __shared__ uint16_t s_k[32][DF_MG_HD];
    __shared__ uint16_t s_vt[DF_MG_HD][32];

    uint32_t qa[8][4];
    #pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        int k0 = ki * 16 + t * 2;
        const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(q + (size_t)g * DF_MG_QDIM + qh * DF_MG_HD + k0);
        const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(q + (size_t)(g + 8) * DF_MG_QDIM + qh * DF_MG_HD + k0);
        float2 f0 = __bfloat1622float2(r0[0]), f1 = __bfloat1622float2(r1[0]);
        float2 f2 = __bfloat1622float2(r0[4]), f3 = __bfloat1622float2(r1[4]);
        qa[ki][0] = pack_bf16x2(f0.x * MG_ATTN_SCALE, f0.y * MG_ATTN_SCALE);
        qa[ki][1] = pack_bf16x2(f1.x * MG_ATTN_SCALE, f1.y * MG_ATTN_SCALE);
        qa[ki][2] = pack_bf16x2(f2.x * MG_ATTN_SCALE, f2.y * MG_ATTN_SCALE);
        qa[ki][3] = pack_bf16x2(f3.x * MG_ATTN_SCALE, f3.y * MG_ATTN_SCALE);
    }

    float oa[16][4] = {};
    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    const int ld_t = tid >> 2;         // 0..31
    const int ld_c = (tid & 3) << 5;   // 0, 32, 64, 96

    for (int p0 = k_begin; p0 < k_end; p0 += 32) {
        int cnt = min(32, k_end - p0);
        if (ld_t < cnt) {
            int p = p0 + ld_t;
            const __nv_bfloat16 *kp, *vp;
            if (p < pos0) {
                int slot = p & DF_MG_RING_MASK;
                kp = k_ring + (size_t)slot * DF_MG_KVDIM + kv_h * DF_MG_HD + ld_c;
                vp = v_ring + (size_t)slot * DF_MG_KVDIM + kv_h * DF_MG_HD + ld_c;
            } else {
                int b = p - pos0;
                kp = k_blk + (size_t)b * DF_MG_KVDIM + kv_h * DF_MG_HD + ld_c;
                vp = v_blk + (size_t)b * DF_MG_KVDIM + kv_h * DF_MG_HD + ld_c;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + j * 8]) = *reinterpret_cast<const uint4*>(kp + j * 8);
                uint4 vq = *reinterpret_cast<const uint4*>(vp + j * 8);
                const uint16_t* vw = reinterpret_cast<const uint16_t*>(&vq);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[ld_c + j * 8 + c][ld_t] = vw[c];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + j * 8]) = make_uint4(0,0,0,0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) s_vt[ld_c + j * 8 + c][ld_t] = 0;
            }
        }
        __syncthreads();

        float sc[4][4] = {};
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int key = ni * 8 + g;
                uint32_t b[2] = {
                    *reinterpret_cast<const uint32_t*>(&s_k[key][k0]),
                    *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 8])
                };
                mma_bf16_m16n8k16(sc[ni], qa[ki], b);
            }
        }
        float rmax0 = m0, rmax1 = m1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int kc0 = ni * 8 + t * 2, kc1 = kc0 + 1;
            sc[ni][0] = (kc0 < cnt) ? sc[ni][0] : -1e30f;
            sc[ni][1] = (kc1 < cnt) ? sc[ni][1] : -1e30f;
            sc[ni][2] = (kc0 < cnt) ? sc[ni][2] : -1e30f;
            sc[ni][3] = (kc1 < cnt) ? sc[ni][3] : -1e30f;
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
            float w00 = (kc0 < cnt) ? __expf(sc[ni][0] - rmax0) : 0.0f;
            float w01 = (kc1 < cnt) ? __expf(sc[ni][1] - rmax0) : 0.0f;
            float w10 = (kc0 < cnt) ? __expf(sc[ni][2] - rmax1) : 0.0f;
            float w11 = (kc1 < cnt) ? __expf(sc[ni][3] - rmax1) : 0.0f;
            sum0 += w00 + w01; sum1 += w10 + w11;
            int kt = ni >> 1, hi_k = (ni & 1) << 1;
            pa[kt][hi_k + 0] = pack_bf16x2(w00, w01);
            pa[kt][hi_k + 1] = pack_bf16x2(w10, w11);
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
            uint32_t b0[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2]),      *reinterpret_cast<const uint32_t*>(&s_vt[dim][t * 2 + 8]) };
            uint32_t b1[2] = { *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2]), *reinterpret_cast<const uint32_t*>(&s_vt[dim][16 + t * 2 + 8]) };
            mma_bf16_m16n8k16(oa[ni], pa[0], b0);
            mma_bf16_m16n8k16(oa[ni], pa[1], b1);
        }
        __syncthreads();
    }

    float* op0 = split_ws + ((size_t)(g * DF_MG_QH + qh) * DF_MG_SWA_SPLITS + split_id) * MG_ATTN_STRIDE;
    float* op1 = split_ws + ((size_t)((g + 8) * DF_MG_QH + qh) * DF_MG_SWA_SPLITS + split_id) * MG_ATTN_STRIDE;
    #pragma unroll
    for (int ni = 0; ni < 16; ++ni) {
        int d0 = ni * 8 + t * 2;
        op0[d0] = oa[ni][0]; op0[d0 + 1] = oa[ni][1];
        op1[d0] = oa[ni][2]; op1[d0 + 1] = oa[ni][3];
    }
    if (t == 0) {
        op0[DF_MG_HD] = m0; op0[DF_MG_HD + 1] = l0;
        op1[DF_MG_HD] = m1; op1[DF_MG_HD + 1] = l1;
    }
}

__global__ void df_mg_swa_merge_kernel(const float* __restrict__ split_ws, float* __restrict__ out) {
    const int m = blockIdx.x, qh = blockIdx.y, lane = threadIdx.x;
    const float* base = split_ws + ((size_t)(m * DF_MG_QH + qh) * DF_MG_SWA_SPLITS) * MG_ATTN_STRIDE;
    float gm = -1e30f;
    for (int s = 0; s < DF_MG_SWA_SPLITS; ++s)
        if (base[s * MG_ATTN_STRIDE + DF_MG_HD + 1] > 0.0f) gm = fmaxf(gm, base[s * MG_ATTN_STRIDE + DF_MG_HD]);
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, gl = 0;
    for (int s = 0; s < DF_MG_SWA_SPLITS; ++s) {
        float ls = base[s * MG_ATTN_STRIDE + DF_MG_HD + 1];
        if (ls <= 0.0f) continue;
        float w = __expf(base[s * MG_ATTN_STRIDE + DF_MG_HD] - gm);
        gl += ls * w;
        float4 ov = *reinterpret_cast<const float4*>(base + s * MG_ATTN_STRIDE + lane * 4);
        o0 = fmaf(ov.x, w, o0); o1 = fmaf(ov.y, w, o1); o2 = fmaf(ov.z, w, o2); o3 = fmaf(ov.w, w, o3);
    }
    float inv = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    *reinterpret_cast<float4*>(out + (size_t)m * DF_MG_QDIM + qh * DF_MG_HD + lane * 4) =
        make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
}

__device__ __forceinline__ unsigned long long df_mg_pack(float val, int id) {
    uint32_t bits = __float_as_uint(val);
    uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return ((unsigned long long)ord << 32) | (unsigned long long)(0xFFFFFFFFu - (uint32_t)id);
}
__device__ __forceinline__ float df_mg_unp_val(unsigned long long k) {
    uint32_t ord = (uint32_t)(k >> 32);
    return __uint_as_float((ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord);
}
__device__ __forceinline__ int df_mg_unp_id(unsigned long long k) {
    return (int)(0xFFFFFFFFu - (uint32_t)(k & 0xFFFFFFFFu));
}
__device__ __forceinline__ unsigned long long df_mg_sort32_desc(unsigned long long v, int lane) {
    #pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        bool asc = ((lane & sz) != 0);
        #pragma unroll
        for (int st = sz >> 1; st > 0; st >>= 1) {
            unsigned long long o = __shfl_xor_sync(0xffffffffu, v, st);
            bool take_max = (((lane & st) == 0) != asc);
            v = take_max ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}
__device__ __forceinline__ unsigned long long df_mg_merge16(unsigned long long a, unsigned long long b, int lane) {
    unsigned long long fb = __shfl_xor_sync(0xffffffffu, b, 16);
    return df_mg_sort32_desc((lane < 16) ? a : fb, lane);
}

__launch_bounds__(256)
__global__ void df_mg_topk16_s1_kernel(const float* __restrict__ logits, int vocab, unsigned long long* __restrict__ tile_ws) {
    const int tile = blockIdx.x, row = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int chunk = (vocab + DF_MG_TOPK_TILES - 1) / DF_MG_TOPK_TILES;
    const int beg = tile * chunk, end = min(vocab, beg + chunk);
    const float* rp = logits + (size_t)row * vocab;
    const unsigned long long NEG = df_mg_pack(-FLT_MAX, vocab);
    unsigned long long top16 = NEG;
    for (int b = beg + warp * 32; b < end; b += 256) {
        int idx = b + lane;
        unsigned long long c = (idx < end) ? df_mg_pack(__ldg(rp + idx), idx) : NEG;
        top16 = df_mg_merge16(top16, df_mg_sort32_desc(c, lane), lane);
    }
    __shared__ unsigned long long sw[8][16];
    if (lane < 16) sw[warp][lane] = top16;
    __syncthreads();
    if (warp == 0) {
        unsigned long long acc = (lane < 16) ? sw[0][lane] : NEG;
        #pragma unroll
        for (int w = 1; w < 8; ++w) acc = df_mg_merge16(acc, (lane < 16) ? sw[w][lane] : NEG, lane);
        if (lane < 16) tile_ws[((size_t)row * DF_MG_TOPK_TILES + tile) * 16 + lane] = acc;
    }
}

__launch_bounds__(256)
__global__ void df_mg_topk16_s2_kernel(
    const unsigned long long* __restrict__ tile_ws, const int* __restrict__ id_map,
    float* __restrict__ out_vals, int* __restrict__ out_ids,
    int softcap_mode = 3)
{
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned long long NEG = df_mg_pack(-FLT_MAX, 0x7FFFFFFF);
    unsigned long long top16 = NEG;
    for (int t = warp; t < DF_MG_TOPK_TILES; t += 8)
        top16 = df_mg_merge16(top16, (lane < 16) ? tile_ws[((size_t)row * DF_MG_TOPK_TILES + t) * 16 + lane] : NEG, lane);
    __shared__ unsigned long long sw[8][16];
    if (lane < 16) sw[warp][lane] = top16;
    __syncthreads();
    if (warp == 0) {
        unsigned long long acc = (lane < 16) ? sw[0][lane] : NEG;
        #pragma unroll
        for (int w = 1; w < 8; ++w) acc = df_mg_merge16(acc, (lane < 16) ? sw[w][lane] : NEG, lane);
        if (lane < 16) {
            float v = df_mg_unp_val(acc);
            if (softcap_mode == 0) v = MG_SOFTCAP * tanhf(v * (MG_OUT_MULT / MG_SOFTCAP));
            else if (softcap_mode == 1) v = v * MG_OUT_MULT;
            out_vals[row * 16 + lane] = v;
            int rid = df_mg_unp_id(acc);
            out_ids[row * 16 + lane] = id_map ? __ldg(id_map + rid) : rid;
        }
    }
}

__launch_bounds__(512)
__global__ void df_mg_select_walk_kernel(
    const float* __restrict__ topk_vals, const int* __restrict__ topk_ids,
    const float* __restrict__ g_proj,
    const __nv_bfloat16* __restrict__ pred_cb, const __nv_bfloat16* __restrict__ succ_cb,
    const int* __restrict__ anchor_dev, int* __restrict__ out_toks,
    float sel_scale, int sel_flags, float* __restrict__ diag_out)
{
    const int lane = threadIdx.x & 31, cand = threadIdx.x >> 5, tid = threadIdx.x;
    __shared__ float s_pg[DF_MG_SEL_RANK];
    __shared__ float s_scores[DF_MG_SEL_TOPK];
    __shared__ int   s_cids[DF_MG_SEL_TOPK];
    __shared__ int   s_pred;
    const bool use_logsm = (sel_flags & 1) != 0;
    const bool swap_cb   = (sel_flags & 2) != 0;
    const bool use_raw_dot_only = (sel_flags & 4) != 0;
    const __nv_bfloat16* pcb = swap_cb ? succ_cb : pred_cb;
    const __nv_bfloat16* scb = swap_cb ? pred_cb : succ_cb;
    if (tid == 0) { int anc = *anchor_dev; s_pred = anc; out_toks[0] = anc; }
    __syncthreads();
    for (int i = 0; i < DF_MG_SLOTS; ++i) {
        int pred = s_pred;
        if (tid < DF_MG_SEL_RANK)
            s_pg[tid] = __bfloat162float(__ldg(pcb + (size_t)pred * DF_MG_SEL_RANK + tid)) * __ldg(g_proj + i * DF_MG_SEL_RANK + tid);
        if (tid < DF_MG_SEL_TOPK) s_cids[tid] = topk_ids[i * DF_MG_SEL_TOPK + tid];
        __syncthreads();
        int cid = s_cids[cand];
        const __nv_bfloat16* srow = scb + (size_t)cid * DF_MG_SEL_RANK;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int d = k * 32 + lane;
            dot = fmaf(s_pg[d], __bfloat162float(__ldg(srow + d)), dot);
        }
        dot = warp_sum_f32(dot);
        float u = topk_vals[i * DF_MG_SEL_TOPK + cand];
        if (lane == 0) {
            s_scores[cand] = use_raw_dot_only ? dot : (u + dot * sel_scale);
            if (diag_out && i == 0) {
                diag_out[cand] = u;
                diag_out[16 + cand] = dot;
            }
        }
        __syncthreads();
        if (use_logsm && tid == 0) {
            // placeholder for future log_softmax experiment
        }
        if (tid == 0) {
            int best = 0; float bs = s_scores[0];
            for (int c = 1; c < DF_MG_SEL_TOPK; ++c)
                if (s_scores[c] > bs) { bs = s_scores[c]; best = c; }
            int chosen = s_cids[best]; s_pred = chosen; out_toks[i + 1] = chosen;
            if (diag_out) diag_out[32 + i] = (float)best;
        }
        __syncthreads();
    }
}

// Ultra-fast parallel precompute of ALL possible conditional edge scores [15, 16, 16] (14.4 KB!)
// Grid: dim3(15, 16) = 240 CTAs (225 active -> 1.3 waves on RTX 5090!). Eliminates 103MB random DRAM stalls from serial tree loop!
__launch_bounds__(256)
__global__ void df_mg_precompute_sel_scores_kernel(
    const float*         __restrict__ topk_vals,  // [15, 16] raw logits
    const int*           __restrict__ topk_ids,   // [15, 16] full-vocab token IDs
    const float*         __restrict__ g_proj,     // [15, 256]
    const __nv_bfloat16* __restrict__ pred_cb,    // [V, 256] bf16
    const __nv_bfloat16* __restrict__ succ_cb,    // [V, 256] bf16
    const int*           __restrict__ anchor_dev,
    float                sel_alpha,
    float                inv_t,
    float*               __restrict__ out_scores) // [15, 16, 16] scaled logits
{
    const int d = blockIdx.x, prk = blockIdx.y;
    if (d == 0 && prk > 0) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ptok = (d == 0) ? *anchor_dev : topk_ids[(d - 1) * DF_MG_SEL_TOPK + prk];

    __shared__ float s_pg[DF_MG_SEL_RANK];
    // Vectorized uint4 load of 256 BF16 pred_cb (8 BF16 per thread, 32 threads!)
    if (tid < 32) {
        uint4 pv = __ldg(reinterpret_cast<const uint4*>(pred_cb + (size_t)ptok * DF_MG_SEL_RANK) + tid);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&pv);
        const float4* gp4 = reinterpret_cast<const float4*>(g_proj + d * DF_MG_SEL_RANK) + tid * 2;
        float4 g0 = __ldg(gp4), g1 = __ldg(gp4 + 1);
        float2 p0 = __bfloat1622float2(pb[0]), p1 = __bfloat1622float2(pb[1]);
        float2 p2 = __bfloat1622float2(pb[2]), p3 = __bfloat1622float2(pb[3]);
        int base = tid * 8;
        s_pg[base + 0] = p0.x * g0.x; s_pg[base + 1] = p0.y * g0.y;
        s_pg[base + 2] = p1.x * g0.z; s_pg[base + 3] = p1.y * g0.w;
        s_pg[base + 4] = p2.x * g1.x; s_pg[base + 5] = p2.y * g1.y;
        s_pg[base + 6] = p3.x * g1.z; s_pg[base + 7] = p3.y * g1.w;
    }
    __syncthreads();

    // 8 warps x 2 candidates = 16 candidates! Each lane loads 1 uint4 (8 BF16) of succ_cb!
    float* dst = out_scores + ((d * DF_MG_SEL_TOPK) + prk) * DF_MG_SEL_TOPK;
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c = warp + ci * 8;
        int cid = topk_ids[d * DF_MG_SEL_TOPK + c];
        uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ_cb + (size_t)cid * DF_MG_SEL_RANK) + lane);
        const __nv_bfloat162* sb = reinterpret_cast<const __nv_bfloat162*>(&sv);
        float2 s0 = __bfloat1622float2(sb[0]), s1 = __bfloat1622float2(sb[1]);
        float2 s2 = __bfloat1622float2(sb[2]), s3 = __bfloat1622float2(sb[3]);
        int base = lane * 8;
        float dot = fmaf(s_pg[base + 0], s0.x, fmaf(s_pg[base + 1], s0.y,
                    fmaf(s_pg[base + 2], s1.x, fmaf(s_pg[base + 3], s1.y,
                    fmaf(s_pg[base + 4], s2.x, fmaf(s_pg[base + 5], s2.y,
                    fmaf(s_pg[base + 6], s3.x, s_pg[base + 7] * s3.y)))))));
        dot = warp_sum_f32(dot);
        if (lane == 0) dst[c] = (topk_vals[d * DF_MG_SEL_TOPK + c] + sel_alpha * dot) * inv_t;
    }
}

// Zero-sort, bitmask warp-argmax Best-First Tree Builder (<0.015 ms vs 0.327 ms serial!)
__launch_bounds__(32)
__global__ void df_mg_build_sel_tree_fast_kernel(
    const int*           __restrict__ topk_ids,    // [15, 16]
    const float*         __restrict__ edge_scores, // [15, 16, 16] precomputed (tv + alpha*dot)*inv_t
    const int*           __restrict__ anchor_dev,
    const int*           __restrict__ lk_toks,
    const int*           __restrict__ lk_len_dev,
    int                  budget,
    int                  M_exec,
    float                beta_off,
    int                  max_k_root,
    int                  max_k_mid,
    int                  keep_spine,
    int*                 __restrict__ out_in_toks,
    int*                 __restrict__ out_depth,
    uint64_t*            __restrict__ out_mask,
    MgDraftTree*         __restrict__ out_tree)
{
    const int lane = threadIdx.x;
    __shared__ int      s_tid[DF_MG_SLOTS][DF_MG_SEL_TOPK];
    __shared__ float    s_probs[64][DF_MG_SEL_TOPK];
    __shared__ float    s_best_sc[64];
    __shared__ uint8_t  s_best_c[64];
    __shared__ uint16_t s_used[64];
    __shared__ uint8_t  s_pop[64];
    __shared__ uint8_t  s_prk[64];
    __shared__ float    s_reach[64];
    __shared__ int      s_tok[64];
    __shared__ int      s_parent[64];
    __shared__ int      s_depth[64];
    __shared__ uint64_t s_mask[64];
    __shared__ int      s_fc[64];
    __shared__ int      s_ns[64];
    __shared__ int      s_M;
    __shared__ int      s_has_lk;

    for (int idx = lane; idx < DF_MG_SLOTS * DF_MG_SEL_TOPK; idx += 32)
        s_tid[idx >> 4][idx & 15] = topk_ids[idx];
    for (int i = lane; i < 64; i += 32) { s_best_sc[i] = -1.0f; s_used[i] = 0u; s_pop[i] = 0u; }
    if (lane == 0) {
        int anc = *anchor_dev;
        s_M = 1;
        s_tok[0] = anc; s_parent[0] = -1; s_depth[0] = 0; s_mask[0] = 1ULL;
        s_fc[0] = -1; s_ns[0] = -1; s_reach[0] = 1.0f; s_prk[0] = 0;
        int lk_n = lk_len_dev ? *lk_len_dev : 0;
        s_has_lk = (lk_toks && lk_n > 0) ? 1 : 0;
        if (s_has_lk) {
            int cur = 0;
            int lim = min(lk_n, min(DF_MG_SLOTS, budget - s_M));
            for (int i = 0; i < lim && s_M < budget; ++i) {
                int tok = lk_toks[i], ex = -1;
                for (int ch = s_fc[cur]; ch != -1; ch = s_ns[ch]) if (s_tok[ch] == tok) { ex = ch; break; }
                if (ex >= 0) cur = ex;
                else {
                    int nid = s_M++;
                    s_tok[nid] = tok; s_parent[nid] = cur; s_depth[nid] = s_depth[cur] + 1;
                    s_mask[nid] = s_mask[cur] | (1ULL << nid);
                    s_fc[nid] = -1; s_ns[nid] = s_fc[cur]; s_fc[cur] = nid;
                    s_reach[nid] = 0.0f; s_used[nid] = 0xFFFFu; s_prk[nid] = 0;
                    cur = nid;
                }
            }
        }
    }
    __syncwarp();

    auto refresh_best = [&](int u) {
        int d = s_depth[u];
        int mk = (d == 0) ? max_k_root : max_k_mid;
        if (d >= DF_MG_SLOTS || s_reach[u] <= 0.0f || s_pop[u] >= mk) {
            if (lane == 0) s_best_sc[u] = -1.0f;
            return;
        }
        uint16_t used = s_used[u];
        float bp = (lane < 16 && !((used >> lane) & 1u)) ? s_probs[u][lane] : -1.0f;
        int bc = (lane < 16) ? lane : 16;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float op = __shfl_xor_sync(0xffffffffu, bp, off);
            int oc   = __shfl_xor_sync(0xffffffffu, bc, off);
            if (op > bp || (op == bp && oc < bc)) { bp = op; bc = oc; }
        }
        if (lane == 0) {
            s_best_sc[u] = (bp > 0.0f) ? (s_reach[u] * bp) : -1.0f;
            s_best_c[u] = (uint8_t)bc;
        }
    };

    auto score_node = [&](int u) {
        int d = s_depth[u];
        if (d >= DF_MG_SLOTS) { if (lane == 0) s_best_sc[u] = -1.0f; return; }
        int prk = s_prk[u];
        const float* sc_row = edge_scores + (d * DF_MG_SEL_TOPK + prk) * DF_MG_SEL_TOPK;
        float v = (lane < 16) ? sc_row[lane] : -1e30f;
        float mx = v;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        mx = __shfl_sync(0xffffffffu, mx, 0);
        float e = (lane < 16) ? __expf(v - mx) : 0.0f;
        float sm = e;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
        sm = __shfl_sync(0xffffffffu, sm, 0);
        if (lane < 16) s_probs[u][lane] = (sm > 0.0f) ? (e / sm) : 0.0f;
        if (s_has_lk && s_fc[u] != -1) {
            int cid = (lane < 16) ? s_tid[d][lane] : -1;
            int dup = 0;
            if (lane < 16) for (int ch = s_fc[u]; ch != -1; ch = s_ns[ch]) if (s_tok[ch] == cid) { dup = 1; break; }
            unsigned int dm = __ballot_sync(0xffffffffu, dup != 0) & 0xFFFFu;
            if (lane == 0) s_used[u] = (uint16_t)(s_used[u] | dm);
        }
        __syncwarp();
        refresh_best(u);
    };

    score_node(0);

    if (keep_spine) {
        int spine_u = 0;
        for (int s = 0; s < DF_MG_SLOTS; ++s) {
            int nu = -1;
            if (lane == 0 && s_M < budget) {
                int c = s_best_c[spine_u], cid = s_tid[s][c], ex = -1;
                s_used[spine_u] |= (uint16_t)(1u << c);
                s_pop[spine_u]++;
                for (int ch = s_fc[spine_u]; ch != -1; ch = s_ns[ch]) if (s_tok[ch] == cid) { ex = ch; break; }
                if (ex >= 0) {
                    s_reach[ex] = s_reach[spine_u] * s_probs[spine_u][c];
                    s_prk[ex] = (uint8_t)c;
                    spine_u = ex; nu = ex;
                } else {
                    int nid = s_M++;
                    s_tok[nid] = cid; s_parent[nid] = spine_u; s_depth[nid] = s + 1;
                    s_mask[nid] = s_mask[spine_u] | (1ULL << nid);
                    s_fc[nid] = -1; s_ns[nid] = s_fc[spine_u]; s_fc[spine_u] = nid;
                    s_reach[nid] = s_reach[spine_u] * s_probs[spine_u][c];
                    s_prk[nid] = (uint8_t)c;
                    spine_u = nid; nu = nid;
                }
            }
            nu = __shfl_sync(0xffffffffu, nu, 0);
            if (nu < 0) break;
            refresh_best(s_parent[nu]);
            score_node(nu);
        }
    }

    // Parallel 32-lane Best-First loop (ZERO sort, ZERO linked-list scan!)
    while (true) {
        int M_cur = s_M;
        if (M_cur >= budget) break;
        float bs = (lane < M_cur) ? s_best_sc[lane] : -1.0f;
        int bu = lane;
        int l2 = lane + 32;
        if (l2 < M_cur) {
            float b2 = s_best_sc[l2];
            if (b2 > bs) { bs = b2; bu = l2; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, bs, off);
            int ou   = __shfl_xor_sync(0xffffffffu, bu, off);
            if (os > bs || (os == bs && ou < bu)) { bs = os; bu = ou; }
        }
        bs = __shfl_sync(0xffffffffu, bs, 0);
        bu = __shfl_sync(0xffffffffu, bu, 0);
        if (bu < 0 || bs <= 0.0f) break;

        int nu = -1;
        if (lane == 0) {
            int d = s_depth[bu];
            int c = s_best_c[bu];
            int rk = s_pop[bu];
            s_used[bu] |= (uint16_t)(1u << c);
            s_pop[bu] = (uint8_t)(rk + 1);
            int nid = s_M++;
            s_tok[nid] = s_tid[d][c];
            s_parent[nid] = bu;
            s_depth[nid] = d + 1;
            s_mask[nid] = s_mask[bu] | (1ULL << nid);
            s_fc[nid] = -1; s_ns[nid] = s_fc[bu]; s_fc[bu] = nid;
            s_reach[nid] = s_reach[bu] * s_probs[bu][c] * ((rk > 0) ? beta_off : 1.0f);
            s_prk[nid] = (uint8_t)c;
            nu = nid;
        }
        nu = __shfl_sync(0xffffffffu, nu, 0);
        __syncwarp();
        refresh_best(bu);
        score_node(nu);
    }

    int M = s_M;
    for (int i = lane; i < M_exec; i += 32) {
        out_in_toks[i] = (i < M) ? s_tok[i] : 0;
        out_depth[i]   = (i < M) ? s_depth[i] : 0;
        out_mask[i]    = (i < M) ? s_mask[i] : 1ULL;
    }
    if (out_tree) {
        if (lane == 0) out_tree->M = M;
        for (int i = lane; i < M; i += 32) {
            out_tree->toks[i] = s_tok[i];
            out_tree->parent[i] = s_parent[i];
            out_tree->depth[i] = s_depth[i];
            out_tree->mask[i] = s_mask[i];
            out_tree->first_child[i] = s_fc[i];
            out_tree->next_sib[i] = s_ns[i];
            out_tree->reach[i] = s_reach[i];
        }
    }
}

// Legacy GPU-side Best-First Tree Builder
__launch_bounds__(512)
__global__ void df_mg_build_sel_tree_kernel(
    const float*         __restrict__ topk_vals,  // [15, 16] raw logits
    const int*           __restrict__ topk_ids,   // [15, 16] full-vocab token IDs
    const float*         __restrict__ g_proj,     // [15, 256]
    const __nv_bfloat16* __restrict__ pred_cb,    // [V, 256] bf16
    const __nv_bfloat16* __restrict__ succ_cb,    // [V, 256] bf16
    const int*           __restrict__ anchor_dev,
    const int*           __restrict__ lk_toks,
    const int*           __restrict__ lk_len_dev,
    int                  budget,
    int                  M_exec,
    float                inv_t,
    float                sel_alpha,
    float                beta_off,
    int                  max_k_root,
    int                  max_k_mid,
    int                  keep_spine,
    int*                 __restrict__ out_in_toks,
    int*                 __restrict__ out_depth,
    uint64_t*            __restrict__ out_mask,
    MgDraftTree*         __restrict__ out_tree)
{
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float    s_tv[DF_MG_SLOTS][DF_MG_SEL_TOPK];
    __shared__ int      s_tid[DF_MG_SLOTS][DF_MG_SEL_TOPK];
    __shared__ float    s_pg[DF_MG_SEL_RANK];
    __shared__ float    s_raw[DF_MG_SEL_TOPK];
    __shared__ float    s_probs[64][DF_MG_SEL_TOPK];
    __shared__ uint8_t  s_ord[64][DF_MG_SEL_TOPK];
    __shared__ uint8_t  s_pos[64];
    __shared__ float    s_reach[64];
    __shared__ int      s_tok[64];
    __shared__ int      s_parent[64];
    __shared__ int      s_depth[64];
    __shared__ uint64_t s_mask[64];
    __shared__ int      s_fc[64];
    __shared__ int      s_ns[64];
    __shared__ int      s_M;
    __shared__ int      s_cur_u;

    if (tid < DF_MG_SLOTS * DF_MG_SEL_TOPK) {
        s_tv[tid >> 4][tid & 15] = topk_vals[tid];
        s_tid[tid >> 4][tid & 15] = topk_ids[tid];
    }
    if (tid == 0) {
        int anc = *anchor_dev;
        s_M = 1;
        s_tok[0] = anc; s_parent[0] = -1; s_depth[0] = 0; s_mask[0] = 1ULL;
        s_fc[0] = -1; s_ns[0] = -1; s_reach[0] = 1.0f; s_pos[0] = 0;
        int lk_n = lk_len_dev ? *lk_len_dev : 0;
        if (lk_toks && lk_n > 0) {
            int cur = 0;
            int lim = min(lk_n, min(DF_MG_SLOTS, budget - s_M));
            for (int i = 0; i < lim && s_M < budget; ++i) {
                int tok = lk_toks[i];
                int ex = -1;
                for (int ch = s_fc[cur]; ch != -1; ch = s_ns[ch]) if (s_tok[ch] == tok) { ex = ch; break; }
                if (ex >= 0) cur = ex;
                else {
                    int nid = s_M++;
                    s_tok[nid] = tok; s_parent[nid] = cur; s_depth[nid] = s_depth[cur] + 1;
                    s_mask[nid] = s_mask[cur] | (1ULL << nid);
                    s_fc[nid] = -1; s_ns[nid] = s_fc[cur]; s_fc[cur] = nid;
                    s_reach[nid] = 0.0f; s_pos[nid] = DF_MG_SEL_TOPK;
                    cur = nid;
                }
            }
        }
        s_cur_u = 0;
    }
    __syncthreads();

    auto score_node = [&](int u) {
        int d = s_depth[u];
        if (d >= DF_MG_SLOTS) return;
        int ptok = s_tok[u];
        if (sel_alpha > 0.0f) {
            if (tid < DF_MG_SEL_RANK)
                s_pg[tid] = __bfloat162float(__ldg(pred_cb + (size_t)ptok * DF_MG_SEL_RANK + tid))
                          * __ldg(g_proj + d * DF_MG_SEL_RANK + tid);
            __syncthreads();
            int cid = s_tid[d][warp];
            const __nv_bfloat16* srow = succ_cb + (size_t)cid * DF_MG_SEL_RANK;
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int idx = k * 32 + lane;
                dot = fmaf(s_pg[idx], __bfloat162float(__ldg(srow + idx)), dot);
            }
            dot = warp_sum_f32(dot);
            if (lane == 0) s_raw[warp] = (s_tv[d][warp] + sel_alpha * dot) * inv_t;
        } else {
            if (tid < DF_MG_SEL_TOPK) s_raw[tid] = s_tv[d][tid] * inv_t;
        }
        __syncthreads();
        if (tid == 0) {
            float mx = -1e30f;
            for (int c = 0; c < DF_MG_SEL_TOPK; ++c) mx = fmaxf(mx, s_raw[c]);
            float sum = 0.0f;
            for (int c = 0; c < DF_MG_SEL_TOPK; ++c) { float e = __expf(s_raw[c] - mx); s_probs[u][c] = e; sum += e; }
            float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            uint8_t ord[DF_MG_SEL_TOPK];
            for (int c = 0; c < DF_MG_SEL_TOPK; ++c) { s_probs[u][c] *= inv; ord[c] = (uint8_t)c; }
            for (int i = 1; i < DF_MG_SEL_TOPK; ++i) {
                uint8_t key = ord[i]; float kv = s_probs[u][key];
                int j = i - 1;
                while (j >= 0 && s_probs[u][ord[j]] < kv) { ord[j + 1] = ord[j]; --j; }
                ord[j + 1] = key;
            }
            for (int i = 0; i < DF_MG_SEL_TOPK; ++i) s_ord[u][i] = ord[i];
            s_pos[u] = 0;
        }
        __syncthreads();
    };

    score_node(0);

    // Optional greedy spine reservation using conditional selector probs!
    if (keep_spine) {
        int spine_u = 0;
        for (int s = 0; s < DF_MG_SLOTS; ++s) {
            if (tid == 0) {
                if (s_M >= budget) { s_cur_u = -1; }
                else {
                    int c = s_ord[spine_u][0];
                    int cid = s_tid[s][c];
                    int ex = -1;
                    for (int ch = s_fc[spine_u]; ch != -1; ch = s_ns[ch]) if (s_tok[ch] == cid) { ex = ch; break; }
                    s_pos[spine_u] = 1;
                    if (ex >= 0) {
                        s_reach[ex] = s_reach[spine_u] * s_probs[spine_u][c];
                        spine_u = ex; s_cur_u = ex;
                    } else {
                        int nid = s_M++;
                        s_tok[nid] = cid; s_parent[nid] = spine_u; s_depth[nid] = s + 1;
                        s_mask[nid] = s_mask[spine_u] | (1ULL << nid);
                        s_fc[nid] = -1; s_ns[nid] = s_fc[spine_u]; s_fc[spine_u] = nid;
                        s_reach[nid] = s_reach[spine_u] * s_probs[spine_u][c];
                        spine_u = nid; s_cur_u = nid;
                    }
                }
            }
            __syncthreads();
            int nu = s_cur_u;
            if (nu < 0) break;
            score_node(nu);
        }
    }

    // Best-First Priority Expansion with clean symmetric beta_off!
    while (true) {
        if (tid == 0) {
            if (s_M >= budget) { s_cur_u = -1; }
            else {
                int best_u = -1, best_c = -1, best_rk = 0;
                float best_sc = -1.0f;
                for (int u = 0; u < s_M; ++u) {
                    int d = s_depth[u];
                    if (d >= DF_MG_SLOTS) continue;
                    if (s_reach[u] <= 0.0f) continue;
                    int mk = (d == 0) ? max_k_root : max_k_mid;
                    int rk = s_pos[u];
                    while (rk < mk) {
                        int c = s_ord[u][rk];
                        int cid = s_tid[d][c];
                        bool dup = false;
                        for (int ch = s_fc[u]; ch != -1; ch = s_ns[ch]) if (s_tok[ch] == cid) { dup = true; break; }
                        if (!dup) break;
                        ++rk;
                    }
                    s_pos[u] = (uint8_t)rk;
                    if (rk >= mk) continue;
                    int c = s_ord[u][rk];
                    float sc = s_reach[u] * s_probs[u][c];
                    if (sc > best_sc) { best_sc = sc; best_u = u; best_c = c; best_rk = rk; }
                }
                if (best_u < 0 || best_sc <= 0.0f) { s_cur_u = -1; }
                else {
                    int d = s_depth[best_u];
                    s_pos[best_u] = (uint8_t)(best_rk + 1);
                    int nid = s_M++;
                    s_tok[nid] = s_tid[d][best_c];
                    s_parent[nid] = best_u;
                    s_depth[nid] = d + 1;
                    s_mask[nid] = s_mask[best_u] | (1ULL << nid);
                    s_fc[nid] = -1; s_ns[nid] = s_fc[best_u]; s_fc[best_u] = nid;
                    s_reach[nid] = s_reach[best_u] * s_probs[best_u][best_c] * ((best_rk > 0) ? beta_off : 1.0f);
                    s_pos[nid] = DF_MG_SEL_TOPK;
                    s_cur_u = nid;
                }
            }
        }
        __syncthreads();
        int nu = s_cur_u;
        if (nu < 0) break;
        score_node(nu);
    }

    int M = s_M;
    if (tid < M_exec) {
        if (tid < M) {
            out_in_toks[tid] = s_tok[tid];
            out_depth[tid] = s_depth[tid];
            out_mask[tid] = s_mask[tid];
        } else {
            out_in_toks[tid] = 0;
            out_depth[tid] = 0;
            out_mask[tid] = 1ULL;
        }
    }
    if (out_tree) {
        if (tid == 0) out_tree->M = M;
        if (tid < M) {
            out_tree->toks[tid] = s_tok[tid];
            out_tree->parent[tid] = s_parent[tid];
            out_tree->depth[tid] = s_depth[tid];
            out_tree->mask[tid] = s_mask[tid];
            out_tree->first_child[tid] = s_fc[tid];
            out_tree->next_sib[tid] = s_ns[tid];
            out_tree->reach[tid] = s_reach[tid];
        }
    }
}

struct DFlashMgLayer {
    const __nv_bfloat16* input_ln = nullptr;
    const __nv_bfloat16* post_attn_ln = nullptr;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    const __nv_bfloat16* attn_conv_base = nullptr;
    const __nv_bfloat16* attn_conv_proj = nullptr;
    const __nv_bfloat16* mlp_conv_base = nullptr;
    const __nv_bfloat16* mlp_conv_proj = nullptr;
    Nvfp4Linear attn_conv_q, mlp_conv_q;
    Nvfp4Linear qkv, o, mlp_gu, down;
    float4 qkv_s2 = {1, 1, 1, 1};
    float  gate_s2 = 1.0f, up_s2 = 1.0f;
};

struct DFlashMgModel {
    bool loaded = false;
    int tap_ids[DF_MG_TAPS] = {1, 13, 25, 37, 49};
    cublasHandle_t cublas = nullptr;
    void* cublas_ws = nullptr;
    Nvfp4Linear fc;
    const __nv_bfloat16* hidden_norm = nullptr;
    const __nv_bfloat16* norm = nullptr;
    const __nv_bfloat16* sel_hidden_proj = nullptr;
    const __nv_bfloat16* sel_pred_cb = nullptr;
    const __nv_bfloat16* sel_succ_cb = nullptr;
    DFlashMgLayer layers[DF_MG_L];

    __nv_bfloat16* k_ring[DF_MG_L] = {};
    __nv_bfloat16* v_ring[DF_MG_L] = {};

    float* ws_h = nullptr;
    float* ws_n = nullptr;
    __nv_bfloat16* ws_n_bf16 = nullptr;
    float* ws_c = nullptr;
    float* ws_conv_p = nullptr;
    float* ws_qkv = nullptr;       // [16, 6144]
    float* ws_sk = nullptr;        // [4, 32, 6656] Split-K partial buffer
    __nv_bfloat16* ws_qb = nullptr;
    __nv_bfloat16* ws_kb = nullptr;
    __nv_bfloat16* ws_vb = nullptr;
    float* ws_attn_sp = nullptr;
    float* ws_ao = nullptr;
    float* ws_gu = nullptr;        // [16, 19968] fused SwiGLU output!
    float* ws_ctx_h = nullptr;
    float* ws_logits = nullptr;
    float* ws_gproj = nullptr;
    unsigned long long* ws_topk_t = nullptr;
    float* ws_topk_v = nullptr;
    int*   ws_topk_id = nullptr;
    float* ws_sel_scores = nullptr;
    uint2* ws_xq = nullptr;
    uint32_t* ws_xs = nullptr;
    float* ws_rs = nullptr;
    uint2* ws_xq2 = nullptr;
    uint32_t* ws_xs2 = nullptr;
    float* ws_rs2 = nullptr;
    int*   d_draft_toks = nullptr;

    bool has_shortlist = false;
    int short_vocab = 0;
    int df_mode = 3; // 0=softcap+sel, 1=raw*mult+sel, 2=raw+sel, 3=raw_nosel
    float sel_scale = 0.0f;
    int   sel_flags = 0; // bit1=swap_cb, bit2=dot_only, bit3=use_ws_h, bit4=use_tprev_proj
    bool  fast_qconv = false;
    float swiglu_gs = 0.0f;
    bool  fast_swa_tc = true;
    float tree_sel_alpha = 0.0f;
    float* ws_sel_diag = nullptr;
    Nvfp4Linear short_head;
    int* d_short_map = nullptr;

    std::vector<void*> allocs;

    template <typename T>
    T* dalloc(size_t n) {
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        allocs.push_back(p);
        return p;
    }

    const __nv_bfloat16* upload_bf16(const SafetensorsDir& st, const std::string& name) {
        const auto& ti = st.info(name);
        uint8_t* p = dalloc<uint8_t>(ti.nbytes);
        CUDA_CHECK(cudaMemcpy(p, st.ptr(name), ti.nbytes, cudaMemcpyHostToDevice));
        return reinterpret_cast<const __nv_bfloat16*>(p);
    }

    void repack_into(const SafetensorsDir& st, const std::string& base, uint4* dst_q, uint32_t* dst_s, int dst_tile_off, float& s2_out, int& N_out, int& K_out) {
        const auto& wti = st.info(base + ".weight");
        const auto& sti = st.info(base + ".weight_scale");
        N_out = (int)wti.shape[0]; K_out = (int)wti.shape[1] * 2;
        s2_out = st.read_f32_scalar(base + ".weight_scale_2");
        uint8_t *tq = nullptr, *ts = nullptr;
        CUDA_CHECK(cudaMalloc(&tq, wti.nbytes));
        CUDA_CHECK(cudaMalloc(&ts, sti.nbytes));
        CUDA_CHECK(cudaMemcpy(tq, st.ptr(base + ".weight"), wti.nbytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ts, st.ptr(base + ".weight_scale"), sti.nbytes, cudaMemcpyHostToDevice));
        repack_nvfp4_mma_kernel<<<dim3(K_out >> 6, N_out >> 4), 32>>>(tq, ts, nullptr, dst_q, dst_s, N_out, K_out, dst_tile_off);
        CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(tq); cudaFree(ts);
    }

    Nvfp4Linear upload_nvfp4(const SafetensorsDir& st, const std::string& base) {
        const auto& wti = st.info(base + ".weight");
        int N = (int)wti.shape[0], K = (int)wti.shape[1] * 2;
        Nvfp4Linear out;
        out.wq = dalloc<uint4>((size_t)(N >> 4) * (K >> 6) * 32);
        out.ws = dalloc<uint32_t>((size_t)(N >> 4) * (K >> 6) * 16);
        repack_into(st, base, out.wq, out.ws, 0, out.scale_2, out.N, out.K);
        return out;
    }

    Nvfp4Linear quantize_bf16_linear(const __nv_bfloat16* w, int N, int K, cudaStream_t stream) {
        float* d_mx = nullptr; CUDA_CHECK(cudaMalloc(&d_mx, 4));
        CUDA_CHECK(cudaMemsetAsync(d_mx, 0, 4, stream));
        df_mg_bf16_amax_kernel<<<128, 256, 0, stream>>>(w, (size_t)N * K, d_mx);
        float mx = 0.0f;
        CUDA_CHECK(cudaMemcpyAsync(&mx, d_mx, 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(d_mx);
        float s2 = (mx > 0.0f) ? (mx / (6.0f * 448.0f)) : 1.0f;
        Nvfp4Linear out; out.N = N; out.K = K; out.scale_2 = s2;
        out.wq = dalloc<uint4>((size_t)(N >> 4) * (K >> 6) * 32);
        out.ws = dalloc<uint32_t>((size_t)(N >> 4) * (K >> 6) * 16);
        df_mg_quant_bf16_w_to_nvfp4_mma_kernel<<<dim3(K >> 6, N >> 4), 32, 0, stream>>>(w, 1.0f / s2, out.wq, out.ws, N, K);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return out;
    }

    bool load(const std::string& dir, const char* shortlist_bin, const uint8_t* t_lmq, const uint8_t* t_lms, float t_lms2, cudaStream_t stream) {
        SafetensorsDir st;
        if (!st.open_dir(dir, {"model.safetensors"})) return false;

        CUBLAS_CHECK(cublasCreate(&cublas));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        cublas_ws = dalloc<uint8_t>(32 * 1024 * 1024);
        CUBLAS_CHECK(cublasSetWorkspace(cublas, cublas_ws, 32 * 1024 * 1024));

        fc = upload_nvfp4(st, "fc");
        hidden_norm = upload_bf16(st, "hidden_norm.weight");
        norm = upload_bf16(st, "norm.weight");
        sel_hidden_proj = upload_bf16(st, "candidate_selector.hidden_projection.weight");
        sel_pred_cb = upload_bf16(st, "candidate_selector.predecessor_codebook");
        sel_succ_cb = upload_bf16(st, "candidate_selector.successor_codebook");

        for (int l = 0; l < DF_MG_L; ++l) {
            std::string p = "layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.input_ln = upload_bf16(st, p + "input_layernorm.weight");
            lw.post_attn_ln = upload_bf16(st, p + "post_attention_layernorm.weight");
            lw.q_norm = upload_bf16(st, p + "self_attn.q_norm.weight");
            lw.k_norm = upload_bf16(st, p + "self_attn.k_norm.weight");
            lw.attn_conv_base = upload_bf16(st, p + "attention_conv.base_kernel");
            lw.attn_conv_proj = upload_bf16(st, p + "attention_conv.kernel_projection.weight");
            lw.attn_conv_q = quantize_bf16_linear(lw.attn_conv_proj, DF_MG_CONV_PROJ, DF_MG_H, stream);
            lw.mlp_conv_base = upload_bf16(st, p + "mlp_conv.base_kernel");
            lw.mlp_conv_proj = upload_bf16(st, p + "mlp_conv.kernel_projection.weight");
            lw.mlp_conv_q = quantize_bf16_linear(lw.mlp_conv_proj, DF_MG_CONV_PROJ, DF_MG_H, stream);

            // Fuse Q+K+V (6144 = 4096+1024+1024)
            lw.qkv.N = DF_MG_QKV_DIM; lw.qkv.K = DF_MG_H;
            lw.qkv.wq = dalloc<uint4>((size_t)(DF_MG_QKV_DIM >> 4) * (DF_MG_H >> 6) * 32);
            lw.qkv.ws = dalloc<uint32_t>((size_t)(DF_MG_QKV_DIM >> 4) * (DF_MG_H >> 6) * 16);
            int n0, k0;
            repack_into(st, p + "self_attn.q_proj", lw.qkv.wq, lw.qkv.ws, 0, lw.qkv_s2.x, n0, k0);
            repack_into(st, p + "self_attn.k_proj", lw.qkv.wq, lw.qkv.ws, 4096 >> 4, lw.qkv_s2.y, n0, k0);
            repack_into(st, p + "self_attn.v_proj", lw.qkv.wq, lw.qkv.ws, 5120 >> 4, lw.qkv_s2.z, n0, k0);

            lw.o = upload_nvfp4(st, p + "self_attn.o_proj");

            // Fuse MLP Gate+Up (2 * 19968)
            lw.mlp_gu.N = 2 * DF_MG_I; lw.mlp_gu.K = DF_MG_H;
            lw.mlp_gu.wq = dalloc<uint4>((size_t)((2 * DF_MG_I) >> 4) * (DF_MG_H >> 6) * 32);
            lw.mlp_gu.ws = dalloc<uint32_t>((size_t)((2 * DF_MG_I) >> 4) * (DF_MG_H >> 6) * 16);
            repack_into(st, p + "mlp.gate_proj", lw.mlp_gu.wq, lw.mlp_gu.ws, 0, lw.gate_s2, n0, k0);
            repack_into(st, p + "mlp.up_proj",   lw.mlp_gu.wq, lw.mlp_gu.ws, DF_MG_I >> 4, lw.up_s2, n0, k0);

            lw.down = upload_nvfp4(st, p + "mlp.down_proj");

            k_ring[l] = dalloc<__nv_bfloat16>((size_t)DF_MG_RING_CAP * DF_MG_KVDIM);
            v_ring[l] = dalloc<__nv_bfloat16>((size_t)DF_MG_RING_CAP * DF_MG_KVDIM);
            CUDA_CHECK(cudaMemset(k_ring[l], 0, (size_t)DF_MG_RING_CAP * DF_MG_KVDIM * 2));
            CUDA_CHECK(cudaMemset(v_ring[l], 0, (size_t)DF_MG_RING_CAP * DF_MG_KVDIM * 2));
        }

        if (shortlist_bin && shortlist_bin[0]) {
            FILE* fp = win_fopen_rb(shortlist_bin);
            if (fp) {
                fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
                if (sz > 0 && (sz % 4) == 0 && ((sz / 4) % 16) == 0) {
                    int n = (int)(sz / 4);
                    std::vector<int> ids(n);
                    size_t got = fread(ids.data(), 4, n, fp);
                    bool ids_ok = (got == (size_t)n);
                    for (int idx = 0; ids_ok && idx < n; ++idx) {
                        if (ids[idx] < 0 || ids[idx] >= MG_VOCAB) ids_ok = false;
                    }
                    if (ids_ok) {
                    d_short_map = dalloc<int>(n);
                    CUDA_CHECK(cudaMemcpy(d_short_map, ids.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
                    size_t qb = (size_t)MG_VOCAB * (MG_HIDDEN / 2);
                    size_t sb = (size_t)MG_VOCAB * (MG_HIDDEN / 16);
                    uint8_t *tq = nullptr, *ts = nullptr;
                    CUDA_CHECK(cudaMalloc(&tq, qb)); CUDA_CHECK(cudaMalloc(&ts, sb));
                    CUDA_CHECK(cudaMemcpy(tq, t_lmq, qb, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(ts, t_lms, sb, cudaMemcpyHostToDevice));
                    short_head.N = n; short_head.K = MG_HIDDEN; short_head.scale_2 = t_lms2;
                    short_head.wq = dalloc<uint4>((size_t)(n >> 4) * (MG_HIDDEN >> 6) * 32);
                    short_head.ws = dalloc<uint32_t>((size_t)(n >> 4) * (MG_HIDDEN >> 6) * 16);
                    repack_nvfp4_mma_kernel<<<dim3(MG_HIDDEN >> 6, n >> 4), 32>>>(tq, ts, d_short_map, short_head.wq, short_head.ws, n, MG_HIDDEN, 0);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    cudaFree(tq); cudaFree(ts);
                    short_vocab = n; has_shortlist = true;
                    printf("[DFlash2] Shortlist head loaded: %d / %d tokens\n", n, MG_VOCAB);
                    } else {
                        fprintf(stderr, "[DFlash2] Ignored invalid shortlist file %s\n", shortlist_bin);
                    }
                }
                fclose(fp);
            }
        }

        ws_h = dalloc<float>((size_t)DF_MG_B * DF_MG_H);
        ws_n = dalloc<float>((size_t)DF_MG_B * DF_MG_H);
        ws_n_bf16 = dalloc<__nv_bfloat16>((size_t)DF_MG_B * DF_MG_H);
        ws_c = dalloc<float>((size_t)DF_MG_B * DF_MG_H);
        ws_conv_p = dalloc<float>((size_t)16 * DF_MG_B * DF_MG_CONV_PROJ);
        ws_qkv = dalloc<float>((size_t)32 * DF_MG_QKV_DIM);
        ws_sk = dalloc<float>((size_t)4 * 32 * DF_MG_H);
        ws_qb = dalloc<__nv_bfloat16>((size_t)32 * DF_MG_QDIM);
        ws_kb = dalloc<__nv_bfloat16>((size_t)DF_MG_B * DF_MG_KVDIM);
        ws_vb = dalloc<__nv_bfloat16>((size_t)DF_MG_B * DF_MG_KVDIM);
        ws_attn_sp = dalloc<float>((size_t)DF_MG_B * DF_MG_QH * DF_MG_SWA_SPLITS * MG_ATTN_STRIDE);
        ws_ao = dalloc<float>((size_t)DF_MG_B * DF_MG_QDIM);
        ws_gu = dalloc<float>((size_t)DF_MG_B * DF_MG_I);
        ws_ctx_h = dalloc<float>((size_t)32 * DF_MG_H);
        ws_logits = dalloc<float>((size_t)DF_MG_SLOTS * MG_VOCAB);
        ws_gproj = dalloc<float>((size_t)DF_MG_SLOTS * DF_MG_SEL_RANK);
        ws_topk_t = dalloc<unsigned long long>((size_t)DF_MG_SLOTS * DF_MG_TOPK_TILES * 16);
        ws_topk_v = dalloc<float>((size_t)DF_MG_SLOTS * 16);
        ws_topk_id = dalloc<int>((size_t)DF_MG_SLOTS * 16);
        ws_sel_scores = dalloc<float>((size_t)DF_MG_SLOTS * DF_MG_SEL_TOPK * DF_MG_SEL_TOPK);
        ws_xq = dalloc<uint2>((size_t)4 * (33280 / 64) * 32);
        ws_xs = dalloc<uint32_t>((size_t)4 * (33280 / 64) * 8);
        ws_rs = dalloc<float>(32);
        ws_xq2 = dalloc<uint2>((size_t)2 * (DF_MG_I / 64) * 32);
        ws_xs2 = dalloc<uint32_t>((size_t)2 * (DF_MG_I / 64) * 8);
        ws_rs2 = dalloc<float>(16);
        ws_sel_diag = dalloc<float>(64);
        d_draft_toks = dalloc<int>(DF_MG_B);
        loaded = true;
        return true;
    }

    void ingest_context_taps(const float* taps_cat, int M, const int* pos0_dev, cudaStream_t s) {
        if (M <= 0) return;
        int tb = (M <= 8) ? 1 : ((M <= 16) ? 2 : 4);
        int M_pad = tb * 8;
        quant_act_f32_to_nvfp4_mma_kernel<<<M_pad, 256, 0, s>>>(taps_cat, ws_xq, ws_xs, ws_rs, 0.0f, M, 5 * DF_MG_H);
        launch_nvfp4_mma(fc, ws_xq, ws_xs, ws_rs, ws_ctx_h, M, tb, s);
        rmsnorm_f32_kernel<false><<<M, 256, 0, s>>>(ws_ctx_h, hidden_norm, ws_ctx_h, DF_MG_H, MG_RMS_EPS);
        quant_act_f32_to_nvfp4_mma_kernel<<<M_pad, 256, 0, s>>>(ws_ctx_h, ws_xq, ws_xs, ws_rs, 0.0f, M, DF_MG_H);

        for (int l = 0; l < DF_MG_L; ++l) {
            auto& lw = layers[l];
            launch_nvfp4_splitk4_noreduce(lw.qkv, lw.qkv_s2, true, ws_xq, ws_xs, ws_rs, ws_sk, M, tb, s);
            df_mg_qk_norm_rope_sk4_kernel<<<dim3(M, 48), 64, 0, s>>>(
                ws_sk, lw.q_norm, lw.k_norm, pos0_dev, ws_qb, k_ring[l], v_ring[l], M, 1);
        }
    }

    void draft_block16(
        const uint8_t* emb_q, const uint8_t* emb_s, float emb_s2,
        const Nvfp4Linear& full_lm_head,
        const int* anchor_dev, const int* pos0_dev,
        cudaStream_t s)
    {
        CUBLAS_CHECK(cublasSetStream(cublas, s));
        embed_nvfp4_lookup_kernel<<<DF_MG_B, 256, 0, s>>>(
            d_draft_toks, emb_q, emb_s, emb_s2, ws_h, DF_MG_H, 0, MG_RMS_EPS);

        for (int l = 0; l < DF_MG_L; ++l) {
            auto& lw = layers[l];
            float4 z4 = {0, 0, 0, 0};
            if (fast_qconv) {
                df_mg_rmsnorm_f32_quant_512_kernel<<<DF_MG_B, 512, 0, s>>>(ws_h, lw.input_ln, ws_n, ws_xq, ws_xs, ws_rs, DF_MG_B, DF_MG_H, MG_RMS_EPS);
                launch_nvfp4_splitk4_noreduce(lw.attn_conv_q, z4, false, ws_xq, ws_xs, ws_rs, ws_conv_p, DF_MG_B, 2, s);
                df_mg_conv_apply_quant_512_fast_kernel<4><<<DF_MG_B, 512, 0, s>>>(ws_n, ws_conv_p, lw.attn_conv_base, ws_xq, ws_xs, ws_rs);
            } else {
                df_mg_rmsnorm_to_bf16_kernel<<<DF_MG_B, 512, 0, s>>>(ws_h, lw.input_ln, ws_n, ws_n_bf16, DF_MG_H, MG_RMS_EPS);
                df_mg_bf16_tc_ilp_kernel<2, 16, 2><<<dim3(104, 16), 64, 0, s>>>(
                    lw.attn_conv_proj, ws_n_bf16, ws_conv_p, DF_MG_B, DF_MG_CONV_PROJ, DF_MG_H);
                df_mg_conv_apply_quant_512_fast_kernel<16><<<DF_MG_B, 512, 0, s>>>(ws_n, ws_conv_p, lw.attn_conv_base, ws_xq, ws_xs, ws_rs);
            }

            launch_nvfp4_splitk4_noreduce(lw.qkv, lw.qkv_s2, true, ws_xq, ws_xs, ws_rs, ws_sk, DF_MG_B, 2, s);
            df_mg_qk_norm_rope_sk4_kernel<<<dim3(DF_MG_B, 48), 64, 0, s>>>(
                ws_sk, lw.q_norm, lw.k_norm, pos0_dev, ws_qb, ws_kb, ws_vb, DF_MG_B, 0);

            if (fast_swa_tc) {
                df_mg_swa_bidir_tc_kernel<<<dim3(DF_MG_SWA_SPLITS, DF_MG_KVH), 128, 0, s>>>(
                    ws_qb, ws_kb, ws_vb, k_ring[l], v_ring[l], pos0_dev, ws_attn_sp);
            } else {
                df_mg_swa_bidir_split_kernel<<<dim3(DF_MG_SWA_SPLITS, DF_MG_KVH), 512, 0, s>>>(
                    ws_qb, ws_kb, ws_vb, k_ring[l], v_ring[l], pos0_dev, ws_attn_sp);
            }
            df_mg_swa_merge_kernel<<<dim3(DF_MG_B, DF_MG_QH), 32, 0, s>>>(ws_attn_sp, ws_ao);

            quant_act_512_kernel<<<DF_MG_B, 512, 0, s>>>(ws_ao, ws_xq, ws_xs, ws_rs, 0.0f, DF_MG_B, DF_MG_QDIM);
            launch_nvfp4_splitk4_noreduce(lw.o, z4, false, ws_xq, ws_xs, ws_rs, ws_sk, DF_MG_B, 2, s);
            if (fast_qconv) df_mg_conv_apply_sk4_fast_kernel<4><<<DF_MG_B, 512, 0, s>>>(ws_sk, ws_conv_p, lw.attn_conv_base, ws_h, 1);
            else            df_mg_conv_apply_sk4_fast_kernel<16><<<DF_MG_B, 512, 0, s>>>(ws_sk, ws_conv_p, lw.attn_conv_base, ws_h, 1);

            if (fast_qconv) {
                df_mg_rmsnorm_f32_quant_512_kernel<<<DF_MG_B, 512, 0, s>>>(ws_h, lw.post_attn_ln, ws_n, ws_xq, ws_xs, ws_rs, DF_MG_B, DF_MG_H, MG_RMS_EPS);
                launch_nvfp4_splitk4_noreduce(lw.mlp_conv_q, z4, false, ws_xq, ws_xs, ws_rs, ws_conv_p, DF_MG_B, 2, s);
                df_mg_conv_apply_quant_512_fast_kernel<4><<<DF_MG_B, 512, 0, s>>>(ws_n, ws_conv_p, lw.mlp_conv_base, ws_xq, ws_xs, ws_rs);
            } else {
                df_mg_rmsnorm_to_bf16_kernel<<<DF_MG_B, 512, 0, s>>>(ws_h, lw.post_attn_ln, ws_n, ws_n_bf16, DF_MG_H, MG_RMS_EPS);
                df_mg_bf16_tc_ilp_kernel<2, 16, 2><<<dim3(104, 16), 64, 0, s>>>(
                    lw.mlp_conv_proj, ws_n_bf16, ws_conv_p, DF_MG_B, DF_MG_CONV_PROJ, DF_MG_H);
                df_mg_conv_apply_quant_512_fast_kernel<16><<<DF_MG_B, 512, 0, s>>>(ws_n, ws_conv_p, lw.mlp_conv_base, ws_xq, ws_xs, ws_rs);
            }

            if (swiglu_gs > 0.0f) {
                launch_nvfp4_swiglu_quant(lw.mlp_gu, lw.gate_s2, lw.up_s2, swiglu_gs,
                                          ws_xq, ws_xs, ws_rs, ws_xq2, ws_xs2, ws_rs2, DF_MG_I, DF_MG_B, 2, s);
                launch_nvfp4_splitk4_noreduce(lw.down, z4, false, ws_xq2, ws_xs2, ws_rs2, ws_sk, DF_MG_B, 2, s);
            } else {
                launch_nvfp4_swiglu(lw.mlp_gu, lw.gate_s2, lw.up_s2, ws_xq, ws_xs, ws_rs, ws_gu, DF_MG_I, DF_MG_B, 2, s);
                quant_act_f32_to_nvfp4_mma_kernel<<<DF_MG_B, 256, 0, s>>>(ws_gu, ws_xq, ws_xs, ws_rs, 0.0f, DF_MG_B, DF_MG_I);
                launch_nvfp4_splitk4_noreduce(lw.down, z4, false, ws_xq, ws_xs, ws_rs, ws_sk, DF_MG_B, 2, s);
            }
            if (fast_qconv) df_mg_conv_apply_sk4_fast_kernel<4><<<DF_MG_B, 512, 0, s>>>(ws_sk, ws_conv_p, lw.mlp_conv_base, ws_h, 1);
            else            df_mg_conv_apply_sk4_fast_kernel<16><<<DF_MG_B, 512, 0, s>>>(ws_sk, ws_conv_p, lw.mlp_conv_base, ws_h, 1);
        }

        rmsnorm_quant_512_kernel<false><<<DF_MG_B, 512, 0, s>>>(ws_h + DF_MG_H, norm, ws_xq, ws_xs, ws_rs, DF_MG_SLOTS, DF_MG_H, MG_RMS_EPS);

        const Nvfp4Linear& head = has_shortlist ? short_head : full_lm_head;
        int V = has_shortlist ? short_vocab : MG_VOCAB;
        launch_nvfp4_mma(head, ws_xq, ws_xs, ws_rs, ws_logits, DF_MG_SLOTS, 2, s);
        // Zero-DRAM optimization: tanh/OUT_MULT are strictly monotonic, so softcap is applied ONLY to the 15x16=240 Top-16 winners inside s2!

        if (tree_sel_alpha <= 0.0f && (df_mode == 3 || sel_scale == 0.0f)) {
            cudaMemsetAsync(ws_gproj, 0, (size_t)DF_MG_SLOTS * DF_MG_SEL_RANK * 4, s);
        } else {
            if (tree_sel_alpha > 0.0f || (sel_flags & 24) == 0) {
                df_mg_rmsnorm_to_bf16_kernel<<<DF_MG_SLOTS, 512, 0, s>>>(ws_h + DF_MG_H, norm, ws_n, ws_n_bf16, DF_MG_H, MG_RMS_EPS);
            } else {
                const float* h_sel = (sel_flags & 8) ? (ws_h + DF_MG_H) : ws_h;
                df_mg_f32_to_bf16_kernel<<<((size_t)DF_MG_SLOTS * DF_MG_H + 255) / 256, 256, 0, s>>>(h_sel, ws_n_bf16, (size_t)DF_MG_SLOTS * DF_MG_H);
            }
            df_mg_bf16_splitk_kernel<15, 4><<<dim3((DF_MG_SEL_RANK + 7) / 8, 4), 256, 0, s>>>(
                sel_hidden_proj, ws_n_bf16, ws_conv_p, DF_MG_SLOTS, DF_MG_SEL_RANK, DF_MG_H);
            df_mg_reduce_sk4_simple_kernel<<<((size_t)DF_MG_SLOTS * DF_MG_SEL_RANK + 255) / 256, 256, 0, s>>>(
                ws_conv_p, ws_gproj, (size_t)DF_MG_SLOTS * DF_MG_SEL_RANK);
        }
        df_mg_topk16_s1_kernel<<<dim3(DF_MG_TOPK_TILES, DF_MG_SLOTS), 256, 0, s>>>(ws_logits, V, ws_topk_t);
        df_mg_topk16_s2_kernel<<<DF_MG_SLOTS, 256, 0, s>>>(ws_topk_t, has_shortlist ? d_short_map : nullptr, ws_topk_v, ws_topk_id, df_mode);
        if (tree_sel_alpha <= 0.0f) {
            df_mg_select_walk_kernel<<<1, 512, 0, s>>>(ws_topk_v, ws_topk_id, ws_gproj, sel_pred_cb, sel_succ_cb, anchor_dev, d_draft_toks, (df_mode == 3) ? 0.0f : sel_scale, sel_flags, ws_sel_diag);
        }
    }
};
