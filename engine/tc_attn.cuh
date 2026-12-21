#pragma once
#include "attention.cuh"

// Blackwell / Ampere Tensor Core mma.sync.m16n8k16.row.col.f32.{bf16|f16}
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_f16_m16n8k16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    __half2 v = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}

// ============================================================================
// Tensor-Core Flash-Decoding for GQA-16 (ALL 16 Q-heads share 1 KV-head -> EXACT M=16 tile!)
//   - 1 warp = 1 Q-token x ALL 16 Q-heads (ZERO cross-warp reduction inside tile loop!)
//   - 1 CTA  = (split_id, kv_h, m_tile) with 8 warps (8 Q-tokens sharing 1 K/V tile -> 128x reuse!)
//   - TILE   = 32 keys per iteration (64x faster QK+PV math than scalar warp_sum!)
//   - Writes partial [q_idx, qh, split_id] to split_ws -> merged by mg_attn_merge_gate_sk_kernel!
// ============================================================================
template <bool IS_GLOBAL_FP8, int SPLITS>
__launch_bounds__(256)
__global__ void mg_attn_tc_split_kernel(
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
    const int m_tile   = blockIdx.z;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;  // 0..7
    const int t        = lane & 3;   // 0..3
    const int q_idx    = m_tile * 8 + warp;
    const int qh_base  = kv_h * 16;

    const int pos0 = *pos0_dev;
    const int hi_all = pos0 + M - 1;
    const int lo_all = IS_GLOBAL_FP8 ? 0 : max(0, pos0 - (MG_SWA_WIN - 1));
    const int total_k = hi_all - lo_all + 1;
    const int per = ((total_k + SPLITS - 1) / SPLITS + 31) & ~31; // align to 32 when possible
    const int k_begin = lo_all + split_id * per;
    const int k_end = min(hi_all + 1, k_begin + per);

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

    // Store Q [8 warps][16 Q-heads][128 dims] in bf16 (or fp16 for Global!) in shared memory -> keeps regs < 96!
    __shared__ uint16_t s_k[32][MG_HD];      // 8 KB (bf16 for SWA, f16 for Global)
    __shared__ uint16_t s_vt[MG_HD][32];     // 8 KB transposed V for conflict-free B-frag loads!
    __shared__ float    s_ks[32];
    __shared__ float    s_vs[32];

    // Keep Q in registers as 8 x uint32[4] (32 regs)!
    uint32_t qa[8][4];
    if (q_idx < M) {
        const __nv_bfloat16* qb = q + (size_t)q_idx * MG_QDIM + qh_base * MG_HD;
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            int k0 = ki * 16 + t * 2;
            const __nv_bfloat162* r0 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 0) * MG_HD + k0);
            const __nv_bfloat162* r1 = reinterpret_cast<const __nv_bfloat162*>(qb + (g + 8) * MG_HD + k0);
            float2 f0 = __bfloat1622float2(r0[0]), f1 = __bfloat1622float2(r1[0]);
            float2 f2 = __bfloat1622float2(r0[4]), f3 = __bfloat1622float2(r1[4]);
            if constexpr (IS_GLOBAL_FP8) {
                qa[ki][0] = pack_f16x2(f0.x * MG_ATTN_SCALE, f0.y * MG_ATTN_SCALE);
                qa[ki][1] = pack_f16x2(f1.x * MG_ATTN_SCALE, f1.y * MG_ATTN_SCALE);
                qa[ki][2] = pack_f16x2(f2.x * MG_ATTN_SCALE, f2.y * MG_ATTN_SCALE);
                qa[ki][3] = pack_f16x2(f3.x * MG_ATTN_SCALE, f3.y * MG_ATTN_SCALE);
            } else {
                qa[ki][0] = pack_bf16x2(f0.x * MG_ATTN_SCALE, f0.y * MG_ATTN_SCALE);
                qa[ki][1] = pack_bf16x2(f1.x * MG_ATTN_SCALE, f1.y * MG_ATTN_SCALE);
                qa[ki][2] = pack_bf16x2(f2.x * MG_ATTN_SCALE, f2.y * MG_ATTN_SCALE);
                qa[ki][3] = pack_bf16x2(f3.x * MG_ATTN_SCALE, f3.y * MG_ATTN_SCALE);
            }
        }
    }

    float oa[16][4] = {}; // 64 regs: 16 n8-tiles (= 128 head dims) x {row g/g+8, col 2t/2t+1}
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;

    const int p_q = pos0 + min(q_idx, M - 1);
    const int my_lo = IS_GLOBAL_FP8 ? 0 : max(0, p_q - (MG_SWA_WIN - 1));
    const int ld_t = tid >> 3;        // 0..31 key index in tile
    const int ld_c = (tid & 7) << 4;  // 0..112 dim offset (16 elems/thread)

    for (int p0 = k_begin; p0 < k_end; p0 += 32) {
        const int cnt = min(32, k_end - p0);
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
                uint32_t kw[4] = {kb.x, kb.y, kb.z, kb.w};
                uint32_t vw[4] = {vb.x, vb.y, vb.z, vb.w};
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
                    s_vt[ld_c + w * 4 + 0][ld_t] = vh0_p[0];
                    s_vt[ld_c + w * 4 + 1][ld_t] = vh0_p[1];
                    s_vt[ld_c + w * 4 + 2][ld_t] = vh1_p[0];
                    s_vt[ld_c + w * 4 + 3][ld_t] = vh1_p[1];
                }
            } else {
                int slot = p & MG_SWA_MASK;
                const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + ld_c);
                const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_bf16 + (size_t)slot * MG_KVDIM + kv_h * MG_HD + ld_c);
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = *reinterpret_cast<const uint4*>(kp);
                *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = *reinterpret_cast<const uint4*>(kp + 8);
                uint4 v0 = *reinterpret_cast<const uint4*>(vp);
                uint4 v1 = *reinterpret_cast<const uint4*>(vp + 8);
                const uint16_t* w0 = reinterpret_cast<const uint16_t*>(&v0);
                const uint16_t* w1 = reinterpret_cast<const uint16_t*>(&v1);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    s_vt[ld_c + c][ld_t] = w0[c];
                    s_vt[ld_c + 8 + c][ld_t] = w1[c];
                }
            }
        } else {
            if constexpr (IS_GLOBAL_FP8) { if (ld_c == 0) { s_ks[ld_t] = 0.0f; s_vs[ld_t] = 0.0f; } }
            *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c]) = make_uint4(0,0,0,0);
            *reinterpret_cast<uint4*>(&s_k[ld_t][ld_c + 8]) = make_uint4(0,0,0,0);
            #pragma unroll
            for (int c = 0; c < 16; ++c) s_vt[ld_c + c][ld_t] = 0;
        }
        __syncthreads();

        if (q_idx < M) {
            int tk_beg = max(0, my_lo - p0);
            int tk_end = min(cnt, p_q - p0 + 1);
            if (tk_beg < tk_end) {
                // 1) QK^T: [16, 128] x [32, 128]^T = [16, 32] (4 n8-tiles)
                float sc[4][4] = {};
                #pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    int k0 = ki * 16 + t * 2;
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        int key = ni * 8 + g;
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t*>(&s_k[key][k0]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&s_k[key][k0 + 8]);
                        if constexpr (IS_GLOBAL_FP8) mma_f16_m16n8k16(sc[ni], qa[ki], b);
                        else                         mma_bf16_m16n8k16(sc[ni], qa[ki], b);
                    }
                }

                // 2) Apply FP8 k_sc + causal/window mask + online softmax!
                float rmax0 = m0, rmax1 = m1;
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    int k_c0 = ni * 8 + t * 2;
                    int k_c1 = k_c0 + 1;
                    float ks0 = IS_GLOBAL_FP8 ? s_ks[k_c0] : 1.0f;
                    float ks1 = IS_GLOBAL_FP8 ? s_ks[k_c1] : 1.0f;
                    bool v0 = (k_c0 >= tk_beg && k_c0 < tk_end);
                    bool v1 = (k_c1 >= tk_beg && k_c1 < tk_end);
                    sc[ni][0] = v0 ? (sc[ni][0] * ks0) : -1e30f;
                    sc[ni][1] = v1 ? (sc[ni][1] * ks1) : -1e30f;
                    sc[ni][2] = v0 ? (sc[ni][2] * ks0) : -1e30f;
                    sc[ni][3] = v1 ? (sc[ni][3] * ks1) : -1e30f;
                    rmax0 = fmaxf(rmax0, fmaxf(sc[ni][0], sc[ni][1]));
                    rmax1 = fmaxf(rmax1, fmaxf(sc[ni][2], sc[ni][3]));
                }
                // Max across 4 lanes (t=0..3) holding the 32 keys!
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
                    int k_c0 = ni * 8 + t * 2, k_c1 = k_c0 + 1;
                    bool v0 = (k_c0 >= tk_beg && k_c0 < tk_end);
                    bool v1 = (k_c1 >= tk_beg && k_c1 < tk_end);
                    float w00 = v0 ? __expf(sc[ni][0] - rmax0) : 0.0f;
                    float w01 = v1 ? __expf(sc[ni][1] - rmax0) : 0.0f;
                    float w10 = v0 ? __expf(sc[ni][2] - rmax1) : 0.0f;
                    float w11 = v1 ? __expf(sc[ni][3] - rmax1) : 0.0f;
                    sum0 += w00 + w01;
                    sum1 += w10 + w11;
                    if constexpr (IS_GLOBAL_FP8) {
                        float vs0 = v0 ? s_vs[k_c0] : 0.0f;
                        float vs1 = v1 ? s_vs[k_c1] : 0.0f;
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

                // 3) Rescale old O + accumulate P @ V via Tensor Core m16n8k16!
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
        }
        __syncthreads();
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
