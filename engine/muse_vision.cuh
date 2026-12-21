#pragma once
// Streaming Zero-Idle-VRAM Vision Encoder for Muse Glimmer 1.5 (50L ViT-G/14, width 1536, mixed MXFP8 + NVFP4)
// Matches HF transformers==5.18.0 modeling_muse_glimmer.py (lines 536-943) & imgproc_mg.py!
// Idle VRAM: 0.00 GB | Peak scratch VRAM: ~120 MiB (1 block staged at a time, freed after encode)

#include "nvfp4_kernels.cuh"
#include "safetensors_loader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

static constexpr int MG_VIS_D       = 1536;
static constexpr int MG_VIS_I       = 8960;
static constexpr int MG_VIS_L       = 50;
static constexpr int MG_VIS_H       = 16;
static constexpr int MG_VIS_HD      = 96;
static constexpr int MG_VIS_PATCH   = 14;
static constexpr int MG_VIS_POS_S   = 32; // pos_emb_height == pos_emb_width == 32
static constexpr int MG_VIS_MERGE   = 2;
static constexpr int MG_VIS_OUT_D   = MG_VIS_D * 4; // 6144
static constexpr int MG_VIS_ADAPT_D = 4096;
static constexpr int MG_VIS_LLM_D   = 6656;
static constexpr int MG_IMG_TOK_ID  = 200092;

__device__ __forceinline__ float mg_vis_ue8m0_to_f32(uint8_t e) {
    if (e == 0 || e == 255) return 0.0f;
    return __uint_as_float((uint32_t)e << 23);
}

__global__ void mg_vis_dequant_mxfp8_to_bf16_kernel(
    const __nv_fp8_storage_t* __restrict__ w,
    const uint8_t*            __restrict__ sc_inv, // [N, K/32] UE8M0
    __nv_bfloat16*            __restrict__ out,
    int N, int K)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * K;
    if (idx >= total) return;
    int r = (int)(idx / K), c = (int)(idx % K);
    float s = mg_vis_ue8m0_to_f32(sc_inv[(size_t)r * (K >> 5) + (c >> 5)]);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(w[idx], __NV_E4M3);
    float v = __half2float(*reinterpret_cast<__half*>(&hr)) * s;
    out[idx] = __float2bfloat16(v);
}

__global__ void mg_vis_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ wq, // [N, K/2]
    const uint8_t* __restrict__ ws, // [N, K/16] E4M3
    float          s2,
    __nv_bfloat16* __restrict__ out,
    int N, int K)
{
    size_t p = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t half_total = (size_t)N * (K >> 1);
    if (p >= half_total) return;
    int r = (int)(p / (K >> 1)), c2 = (int)(p % (K >> 1));
    float2 fv = e2m1x2_to_f32x2_dev(wq[p]);
    float s = ue4m3_to_f32_dev(ws[(size_t)r * (K >> 4) + (c2 >> 3)]) * s2;
    out[p * 2 + 0] = __float2bfloat16(fv.x * s);
    out[p * 2 + 1] = __float2bfloat16(fv.y * s);
}

__global__ void mg_vis_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void mg_vis_add_bias_kernel(float* __restrict__ y, const __nv_bfloat16* __restrict__ b, int N, int D) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)N * D) y[idx] += __bfloat162float(b[idx % D]);
}

__global__ void mg_vis_add_pos_emb_kernel(
    float*               __restrict__ h,
    const __nv_bfloat16* __restrict__ pos_tbl, // [32*32, 1536]
    int grid_h, int grid_w)
{
    int p = blockIdx.x;
    int py = p / grid_w, px = p % grid_w;
    // Exact match to F.grid_sample(align_corners=False, padding_mode="zeros")
    float ys = (py + 0.5f) * ((float)MG_VIS_POS_S / (float)grid_h) - 0.5f;
    float xs = (px + 0.5f) * ((float)MG_VIS_POS_S / (float)grid_w) - 0.5f;
    int y0 = (int)floorf(ys), x0 = (int)floorf(xs);
    int y1 = y0 + 1, x1 = x0 + 1;
    float wy1 = ys - (float)y0, wy0 = 1.0f - wy1;
    float wx1 = xs - (float)x0, wx0 = 1.0f - wx1;
    float w00 = (y0 >= 0 && y0 < MG_VIS_POS_S && x0 >= 0 && x0 < MG_VIS_POS_S) ? (wy0 * wx0) : 0.0f;
    float w01 = (y0 >= 0 && y0 < MG_VIS_POS_S && x1 >= 0 && x1 < MG_VIS_POS_S) ? (wy0 * wx1) : 0.0f;
    float w10 = (y1 >= 0 && y1 < MG_VIS_POS_S && x0 >= 0 && x0 < MG_VIS_POS_S) ? (wy1 * wx0) : 0.0f;
    float w11 = (y1 >= 0 && y1 < MG_VIS_POS_S && x1 >= 0 && x1 < MG_VIS_POS_S) ? (wy1 * wx1) : 0.0f;
    int cy0 = max(0, min(MG_VIS_POS_S - 1, y0)), cy1 = max(0, min(MG_VIS_POS_S - 1, y1));
    int cx0 = max(0, min(MG_VIS_POS_S - 1, x0)), cx1 = max(0, min(MG_VIS_POS_S - 1, x1));
    const __nv_bfloat16* r00 = pos_tbl + (size_t)(cy0 * MG_VIS_POS_S + cx0) * MG_VIS_D;
    const __nv_bfloat16* r01 = pos_tbl + (size_t)(cy0 * MG_VIS_POS_S + cx1) * MG_VIS_D;
    const __nv_bfloat16* r10 = pos_tbl + (size_t)(cy1 * MG_VIS_POS_S + cx0) * MG_VIS_D;
    const __nv_bfloat16* r11 = pos_tbl + (size_t)(cy1 * MG_VIS_POS_S + cx1) * MG_VIS_D;
    float* dst = h + (size_t)p * MG_VIS_D;
    for (int d = threadIdx.x; d < MG_VIS_D; d += blockDim.x) {
        dst[d] += w00 * __bfloat162float(r00[d]) + w01 * __bfloat162float(r01[d])
                + w10 * __bfloat162float(r10[d]) + w11 * __bfloat162float(r11[d]);
    }
}

__global__ void mg_vis_layernorm_kernel(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
    float* __restrict__ out_f32, __nv_bfloat16* __restrict__ out_bf16, int D, float eps)
{
    int row = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + (size_t)row * D;
    __shared__ float sm[8];
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += xr[d];
    sum = block_sum_256(sum, sm);
    float mean = sum / (float)D;
    float var = 0.0f;
    for (int d = tid; d < D; d += 256) { float v = xr[d] - mean; var += v * v; }
    var = block_sum_256(var, sm);
    float rstd = rsqrtf(var / (float)D + eps);
    for (int d = tid; d < D; d += 256) {
        float y = (xr[d] - mean) * rstd * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        if (out_f32) out_f32[(size_t)row * D + d] = y;
        if (out_bf16) out_bf16[(size_t)row * D + d] = __float2bfloat16(y);
    }
}

__global__ void mg_vis_gather_rows_kernel(const float* __restrict__ src, const int* __restrict__ idx, float* __restrict__ dst, int N, int D) {
    int r = blockIdx.x;
    if (r >= N) return;
    int sr = idx[r];
    for (int d = threadIdx.x; d < D; d += blockDim.x) dst[(size_t)r * D + d] = src[(size_t)sr * D + d];
}

__global__ void mg_vis_add_res_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void mg_vis_gelu_to_bf16_kernel(float* __restrict__ x, __nv_bfloat16* __restrict__ out_bf16, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float g = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
        x[i] = g;
        if (out_bf16) out_bf16[i] = __float2bfloat16(g);
    }
}

// 2D Axial Vision RoPE (modeling_mg.py lines 766-785 & 874: position_ids = flip(h,w) + 1 -> (w+1, h+1)!)
__global__ void mg_vis_bias_rope_kernel(
    float* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
    const int* __restrict__ pos_y, const int* __restrict__ pos_x, int N)
{
    int p = blockIdx.x, h = blockIdx.y, i = threadIdx.x; // i in 0..47 (HD=96 -> half=48)
    float py = (float)(pos_y[p] + 1);
    float px = (float)(pos_x[p] + 1);
    // freq_h uses row 0 = pos_x+1 (flipped!), freq_w uses row 1 = pos_y+1!
    int is_second = (i >= 24);
    int fi = is_second ? (i - 24) : i;
    float pos = is_second ? py : px;
    float inv_f = powf(10000.0f, -((float)(fi * 2)) / 48.0f);
    float ang = pos * inv_f;
    float s, c; sincosf(ang, &s, &c);
    float* row = x + (size_t)p * MG_VIS_D + h * MG_VIS_HD;
    const __nv_bfloat16* br = bias + h * MG_VIS_HD;
    float x0 = row[i] + __bfloat162float(br[i]);
    float x1 = row[i + 48] + __bfloat162float(br[i + 48]);
    row[i]      = x0 * c - x1 * s;
    row[i + 48] = x1 * c + x0 * s;
}

// Exact bidirectional attention over chunk [beg, end) (16 heads, HD=96)
__global__ void mg_vis_attn_chunk_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const int* __restrict__ cu_seqlens, int n_chunks, float* __restrict__ out)
{
    int p = blockIdx.x, h = blockIdx.y, lane = threadIdx.x; // lane in 0..31 -> 3 dims each!
    int beg = 0, end = 0;
    for (int c = 0; c < n_chunks; ++c) {
        int a = cu_seqlens[c], b = cu_seqlens[c + 1];
        if (p >= a && p < b) { beg = a; end = b; break; }
    }
    const float scale = 1.0f / sqrtf((float)MG_VIS_HD);
    const float* qp = q + (size_t)p * MG_VIS_D + h * MG_VIS_HD;
    float q0 = qp[lane * 3 + 0] * scale, q1 = qp[lane * 3 + 1] * scale, q2 = qp[lane * 3 + 2] * scale;
    float m = -1e30f, l = 0.0f, o0 = 0, o1 = 0, o2 = 0;
    for (int j = beg; j < end; ++j) {
        const float* kp = k + (size_t)j * MG_VIS_D + h * MG_VIS_HD;
        const float* vp = v + (size_t)j * MG_VIS_D + h * MG_VIS_HD;
        float d = warp_sum_f32(q0 * kp[lane * 3 + 0] + q1 * kp[lane * 3 + 1] + q2 * kp[lane * 3 + 2]);
        float mn = fmaxf(m, d);
        float al = (l == 0.0f) ? 0.0f : __expf(m - mn);
        float w = __expf(d - mn);
        l = l * al + w; m = mn;
        o0 = o0 * al + w * vp[lane * 3 + 0];
        o1 = o1 * al + w * vp[lane * 3 + 1];
        o2 = o2 * al + w * vp[lane * 3 + 2];
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (size_t)p * MG_VIS_D + h * MG_VIS_HD;
    op[lane * 3 + 0] = o0 * inv; op[lane * 3 + 1] = o1 * inv; op[lane * 3 + 2] = o2 * inv;
}

// modeling_mg.py line 843: view(-1, 4, D).permute(0, 2, 1).reshape(-1, D*4) -> channel-major [c, 4]!
__global__ void mg_vis_pixel_shuffle_kernel(
    const float* __restrict__ src, const int* __restrict__ shuf_idx, float* __restrict__ dst, int n_out)
{
    int o = blockIdx.x;
    if (o >= n_out) return;
    int i0 = shuf_idx[o * 4 + 0], i1 = shuf_idx[o * 4 + 1], i2 = shuf_idx[o * 4 + 2], i3 = shuf_idx[o * 4 + 3];
    float* dr = dst + (size_t)o * MG_VIS_OUT_D;
    for (int d = threadIdx.x; d < MG_VIS_D; d += blockDim.x) {
        dr[d * 4 + 0] = src[(size_t)i0 * MG_VIS_D + d];
        dr[d * 4 + 1] = src[(size_t)i1 * MG_VIS_D + d];
        dr[d * 4 + 2] = src[(size_t)i2 * MG_VIS_D + d];
        dr[d * 4 + 3] = src[(size_t)i3 * MG_VIS_D + d];
    }
}

struct MgVisionEncoder {
    static bool is_full_attn(int l) {
        // config.json vision_config.layer_types: full every 4th + layer 49!
        return ((l % 4) == 3) || (l == 49);
    }

    static void gemm_bf16(cublasHandle_t h, const __nv_bfloat16* W, const __nv_bfloat16* x, float* y, int M, int N, int K) {
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
            W, CUDA_R_16BF, K, x, CUDA_R_16BF, K, &beta, y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Encodes ONE preprocessed image (h_patches: [grid_h * grid_w, 1176]) -> d_out_embs [grid_h*grid_w/4, 6656]!
    // Allocates & frees ALL scratch buffers per call -> 0.00 GB idle VRAM!
    static bool encode_image(
        const SafetensorsDir& st, const float* h_patches, int grid_h, int grid_w,
        float* d_out_embs, cudaStream_t s)
    {
        int N = grid_h * grid_w;
        int N_out = N / 4;
        if (N <= 0 || (grid_h % 2) != 0 || (grid_w % 2) != 0) return false;

        cublasHandle_t cb = nullptr;
        CUBLAS_CHECK(cublasCreate(&cb));
        CUBLAS_CHECK(cublasSetStream(cb, s));

        // Build window_index (window_size = 32 patches) & reverse_indices & pixel_shuffle_index
        const int WIN = MG_VIS_POS_S; // 32
        std::vector<int> win_idx, cu_win = {0}, pos_y(N), pos_x(N), win_py(N), win_px(N);
        win_idx.reserve(N);
        for (int r = 0; r < grid_h; ++r) for (int c = 0; c < grid_w; ++c) { pos_y[r * grid_w + c] = r; pos_x[r * grid_w + c] = c; }
        for (int wy = 0; wy < grid_h; wy += WIN) {
            for (int wx = 0; wx < grid_w; wx += WIN) {
                int ye = std::min(grid_h, wy + WIN), xe = std::min(grid_w, wx + WIN);
                for (int r = wy; r < ye; ++r)
                    for (int c = wx; c < xe; ++c)
                        win_idx.push_back(r * grid_w + c);
                cu_win.push_back((int)win_idx.size());
            }
        }
        std::vector<int> rev_idx(N);
        for (int i = 0; i < N; ++i) { rev_idx[win_idx[i]] = i; win_py[i] = pos_y[win_idx[i]]; win_px[i] = pos_x[win_idx[i]]; }
        std::vector<int> cu_full = {0, N};
        std::vector<int> shuf_idx; shuf_idx.reserve(N);
        for (int by = 0; by < grid_h; by += 2)
            for (int bx = 0; bx < grid_w; bx += 2) {
                shuf_idx.push_back((by + 0) * grid_w + (bx + 0));
                shuf_idx.push_back((by + 0) * grid_w + (bx + 1));
                shuf_idx.push_back((by + 1) * grid_w + (bx + 0));
                shuf_idx.push_back((by + 1) * grid_w + (bx + 1));
            }

        std::vector<void*> allocs;
        auto dalloc = [&](size_t bytes) -> void* { void* p = nullptr; CUDA_CHECK(cudaMalloc(&p, bytes)); allocs.push_back(p); return p; };
        auto up_bf16 = [&](const std::string& k) -> __nv_bfloat16* {
            const auto& ti = st.info(k);
            void* p = dalloc(ti.nbytes);
            CUDA_CHECK(cudaMemcpyAsync(p, st.ptr(k), ti.nbytes, cudaMemcpyHostToDevice, s));
            return (__nv_bfloat16*)p;
        };

        // Allocate reusable workspace (1 layer max BF16 = 6656 * 4096 * 2 = 54.5 MB!)
        __nv_bfloat16* d_wbf = (__nv_bfloat16*)dalloc((size_t)MG_VIS_LLM_D * MG_VIS_ADAPT_D * 2);
        __nv_bfloat16* d_lbf = (__nv_bfloat16*)dalloc((size_t)32 * 1024 * 2); // dedicated 64 KB norm/bias staging
        uint8_t* d_stage_a = (uint8_t*)dalloc((size_t)MG_VIS_I * MG_VIS_D); // 13.8 MB
        uint8_t* d_stage_b = (uint8_t*)dalloc((size_t)MG_VIS_I * MG_VIS_D / 16 + 4096);
        float* d_h   = (float*)dalloc((size_t)N * MG_VIS_D * 4);
        float* d_tmp = (float*)dalloc((size_t)N * MG_VIS_D * 4);
        float* d_q   = (float*)dalloc((size_t)N * MG_VIS_D * 4);
        float* d_k   = (float*)dalloc((size_t)N * MG_VIS_D * 4);
        float* d_v   = (float*)dalloc((size_t)N * MG_VIS_D * 4);
        float* d_mlp = (float*)dalloc((size_t)N * MG_VIS_I * 4);
        __nv_bfloat16* d_nbf = (__nv_bfloat16*)dalloc((size_t)N * MG_VIS_I * 2);
        __nv_bfloat16* d_xbf = (__nv_bfloat16*)dalloc((size_t)N * MG_VIS_OUT_D * 2);
        float* d_shuf = (float*)dalloc((size_t)N_out * MG_VIS_OUT_D * 4);
        float* d_ad1  = (float*)dalloc((size_t)N_out * MG_VIS_ADAPT_D * 4);
        float* d_ad2  = (float*)dalloc((size_t)N_out * MG_VIS_ADAPT_D * 4);

        int* d_win_idx = (int*)dalloc(N * 4); CUDA_CHECK(cudaMemcpyAsync(d_win_idx, win_idx.data(), N * 4, cudaMemcpyHostToDevice, s));
        int* d_rev_idx = (int*)dalloc(N * 4); CUDA_CHECK(cudaMemcpyAsync(d_rev_idx, rev_idx.data(), N * 4, cudaMemcpyHostToDevice, s));
        int* d_shuf_idx = (int*)dalloc(N * 4); CUDA_CHECK(cudaMemcpyAsync(d_shuf_idx, shuf_idx.data(), N * 4, cudaMemcpyHostToDevice, s));
        int* d_py = (int*)dalloc(N * 4); CUDA_CHECK(cudaMemcpyAsync(d_py, win_py.data(), N * 4, cudaMemcpyHostToDevice, s));
        int* d_px = (int*)dalloc(N * 4); CUDA_CHECK(cudaMemcpyAsync(d_px, win_px.data(), N * 4, cudaMemcpyHostToDevice, s));
        int* d_cu_win = (int*)dalloc(cu_win.size() * 4); CUDA_CHECK(cudaMemcpyAsync(d_cu_win, cu_win.data(), cu_win.size() * 4, cudaMemcpyHostToDevice, s));
        int* d_cu_full = (int*)dalloc(8); CUDA_CHECK(cudaMemcpyAsync(d_cu_full, cu_full.data(), 8, cudaMemcpyHostToDevice, s));

        auto run_mxfp8 = [&](const std::string& base, const __nv_bfloat16* xbf, float* y, int M, int Nout, int K) {
            const auto& wi = st.info(base + ".weight");
            const auto& si = st.info(base + ".weight_scale_inv");
            CUDA_CHECK(cudaMemcpyAsync(d_stage_a, st.ptr(base + ".weight"), wi.nbytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_stage_b, st.ptr(base + ".weight_scale_inv"), si.nbytes, cudaMemcpyHostToDevice, s));
            size_t tot = (size_t)Nout * K;
            mg_vis_dequant_mxfp8_to_bf16_kernel<<<(tot + 255) / 256, 256, 0, s>>>(
                (const __nv_fp8_storage_t*)d_stage_a, d_stage_b, d_wbf, Nout, K);
            gemm_bf16(cb, d_wbf, xbf, y, M, Nout, K);
        };
        auto run_nvfp4 = [&](const std::string& base, const __nv_bfloat16* xbf, float* y, int M, int Nout, int K) {
            const auto& wi = st.info(base + ".weight");
            const auto& si = st.info(base + ".weight_scale");
            float s2 = st.read_f32_scalar(base + ".weight_scale_2");
            CUDA_CHECK(cudaMemcpyAsync(d_stage_a, st.ptr(base + ".weight"), wi.nbytes, cudaMemcpyHostToDevice, s));
            CUDA_CHECK(cudaMemcpyAsync(d_stage_b, st.ptr(base + ".weight_scale"), si.nbytes, cudaMemcpyHostToDevice, s));
            size_t half_tot = (size_t)Nout * (K >> 1);
            mg_vis_dequant_nvfp4_to_bf16_kernel<<<(half_tot + 255) / 256, 256, 0, s>>>(d_stage_a, d_stage_b, s2, d_wbf, Nout, K);
            gemm_bf16(cb, d_wbf, xbf, y, M, Nout, K);
        };

        // 1. Patch embedding + pos emb + ln_pre + window_index gather
        CUDA_CHECK(cudaMemcpyAsync(d_mlp, h_patches, (size_t)N * 1176 * 4, cudaMemcpyHostToDevice, s));
        mg_vis_f32_to_bf16_kernel<<<((size_t)N * 1176 + 255) / 256, 256, 0, s>>>(d_mlp, d_xbf, (size_t)N * 1176);
        auto* pw = up_bf16("model.vision_tower.patch_embedder.patch_embedding.weight");
        gemm_bf16(cb, pw, d_xbf, d_h, N, MG_VIS_D, 1176);
        auto* ptbl = up_bf16("model.vision_tower.patch_embedder.position_embedding_table.weight");
        mg_vis_add_pos_emb_kernel<<<N, 256, 0, s>>>(d_h, ptbl, grid_h, grid_w);
        auto* lnpw = up_bf16("model.vision_tower.ln_pre.weight");
        auto* lnpb = up_bf16("model.vision_tower.ln_pre.bias");
        mg_vis_layernorm_kernel<<<N, 256, 0, s>>>(d_h, lnpw, lnpb, d_tmp, nullptr, MG_VIS_D, 1e-5f);
        mg_vis_gather_rows_kernel<<<N, 256, 0, s>>>(d_tmp, d_win_idx, d_h, N, MG_VIS_D);

        // 2. 50 ViT layers (streamed 1 by 1)
        for (int l = 0; l < MG_VIS_L; ++l) {
            std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
            // reuse small bias/ln buffers via cudaMemcpyAsync into temp device pointers
            __nv_bfloat16* w1 = d_lbf;
            __nv_bfloat16* b1 = w1 + MG_VIS_D;
            __nv_bfloat16* qb = b1 + MG_VIS_D;
            __nv_bfloat16* kb = qb + MG_VIS_D;
            __nv_bfloat16* vb = kb + MG_VIS_D;
            __nv_bfloat16* pb = vb + MG_VIS_D;
            __nv_bfloat16* f1b = d_lbf + 12 * 1024;
            __nv_bfloat16* f2b = d_lbf + 24 * 1024;
            auto load_b = [&](const std::string& k, __nv_bfloat16* dst) {
                CUDA_CHECK(cudaMemcpyAsync(dst, st.ptr(k), st.info(k).nbytes, cudaMemcpyHostToDevice, s));
            };
            load_b(p + "norm1.weight", w1); load_b(p + "norm1.bias", b1);
            load_b(p + "attn.q_proj.bias", qb); load_b(p + "attn.k_proj.bias", kb);
            load_b(p + "attn.v_proj.bias", vb); load_b(p + "attn.proj.bias", pb);

            mg_vis_layernorm_kernel<<<N, 256, 0, s>>>(d_h, w1, b1, nullptr, d_nbf, MG_VIS_D, 1e-5f);
            run_mxfp8(p + "attn.q_proj", d_nbf, d_q, N, MG_VIS_D, MG_VIS_D);
            run_mxfp8(p + "attn.k_proj", d_nbf, d_k, N, MG_VIS_D, MG_VIS_D);
            run_mxfp8(p + "attn.v_proj", d_nbf, d_v, N, MG_VIS_D, MG_VIS_D);
            mg_vis_bias_rope_kernel<<<dim3(N, MG_VIS_H), MG_VIS_HD / 2, 0, s>>>(d_q, qb, d_py, d_px, N);
            mg_vis_bias_rope_kernel<<<dim3(N, MG_VIS_H), MG_VIS_HD / 2, 0, s>>>(d_k, kb, d_py, d_px, N);
            mg_vis_add_bias_kernel<<<((size_t)N * MG_VIS_D + 255) / 256, 256, 0, s>>>(d_v, vb, N, MG_VIS_D);

            bool full = is_full_attn(l);
            mg_vis_attn_chunk_kernel<<<dim3(N, MG_VIS_H), 32, 0, s>>>(
                d_q, d_k, d_v, full ? d_cu_full : d_cu_win, full ? 1 : ((int)cu_win.size() - 1), d_tmp);
            mg_vis_f32_to_bf16_kernel<<<((size_t)N * MG_VIS_D + 255) / 256, 256, 0, s>>>(d_tmp, d_nbf, (size_t)N * MG_VIS_D);
            run_mxfp8(p + "attn.proj", d_nbf, d_tmp, N, MG_VIS_D, MG_VIS_D);
            mg_vis_add_bias_kernel<<<((size_t)N * MG_VIS_D + 255) / 256, 256, 0, s>>>(d_tmp, pb, N, MG_VIS_D);
            mg_vis_add_res_kernel<<<((size_t)N * MG_VIS_D + 255) / 256, 256, 0, s>>>(d_h, d_tmp, (size_t)N * MG_VIS_D);

            load_b(p + "norm2.weight", w1); load_b(p + "norm2.bias", b1);
            load_b(p + "mlp.fc1.bias", f1b);
            load_b(p + "mlp.fc2.bias", f2b);
            mg_vis_layernorm_kernel<<<N, 256, 0, s>>>(d_h, w1, b1, nullptr, d_nbf, MG_VIS_D, 1e-5f);
            run_nvfp4(p + "mlp.fc1", d_nbf, d_mlp, N, MG_VIS_I, MG_VIS_D);
            mg_vis_add_bias_kernel<<<((size_t)N * MG_VIS_I + 255) / 256, 256, 0, s>>>(d_mlp, f1b, N, MG_VIS_I);
            mg_vis_gelu_to_bf16_kernel<<<((size_t)N * MG_VIS_I + 255) / 256, 256, 0, s>>>(d_mlp, d_nbf, (size_t)N * MG_VIS_I);
            run_mxfp8(p + "mlp.fc2", d_nbf, d_tmp, N, MG_VIS_D, MG_VIS_I);
            mg_vis_add_bias_kernel<<<((size_t)N * MG_VIS_D + 255) / 256, 256, 0, s>>>(d_tmp, f2b, N, MG_VIS_D);
            mg_vis_add_res_kernel<<<((size_t)N * MG_VIS_D + 255) / 256, 256, 0, s>>>(d_h, d_tmp, (size_t)N * MG_VIS_D);
        }

        // 3. Unshuffle + ln_post + pixel_shuffle (merge=2, channel-major!)
        mg_vis_gather_rows_kernel<<<N, 256, 0, s>>>(d_h, d_rev_idx, d_tmp, N, MG_VIS_D);
        auto* lnow = up_bf16("model.vision_tower.ln_post.weight");
        auto* lnob = up_bf16("model.vision_tower.ln_post.bias");
        mg_vis_layernorm_kernel<<<N, 256, 0, s>>>(d_tmp, lnow, lnob, d_h, nullptr, MG_VIS_D, 1e-5f);
        mg_vis_pixel_shuffle_kernel<<<N_out, 256, 0, s>>>(d_h, d_shuf_idx, d_shuf, N_out);

        // 4. Adapter (6144 -> 4096 -> 4096, GELU) + Projection (4096 -> 6656) + weightless RMSNorm!
        mg_vis_f32_to_bf16_kernel<<<((size_t)N_out * MG_VIS_OUT_D + 255) / 256, 256, 0, s>>>(d_shuf, d_xbf, (size_t)N_out * MG_VIS_OUT_D);
        CUDA_CHECK(cudaMemcpyAsync(d_wbf, st.ptr("model.vision_adapter.fc1.weight"), (size_t)MG_VIS_ADAPT_D * MG_VIS_OUT_D * 2, cudaMemcpyHostToDevice, s));
        gemm_bf16(cb, d_wbf, d_xbf, d_ad1, N_out, MG_VIS_ADAPT_D, MG_VIS_OUT_D);
        mg_vis_gelu_to_bf16_kernel<<<((size_t)N_out * MG_VIS_ADAPT_D + 255) / 256, 256, 0, s>>>(d_ad1, d_xbf, (size_t)N_out * MG_VIS_ADAPT_D);

        CUDA_CHECK(cudaMemcpyAsync(d_wbf, st.ptr("model.vision_adapter.fc2.weight"), (size_t)MG_VIS_ADAPT_D * MG_VIS_ADAPT_D * 2, cudaMemcpyHostToDevice, s));
        gemm_bf16(cb, d_wbf, d_xbf, d_ad2, N_out, MG_VIS_ADAPT_D, MG_VIS_ADAPT_D);
        mg_vis_gelu_to_bf16_kernel<<<((size_t)N_out * MG_VIS_ADAPT_D + 255) / 256, 256, 0, s>>>(d_ad2, d_xbf, (size_t)N_out * MG_VIS_ADAPT_D);

        CUDA_CHECK(cudaMemcpyAsync(d_wbf, st.ptr("model.vision_projection.weight"), (size_t)MG_VIS_LLM_D * MG_VIS_ADAPT_D * 2, cudaMemcpyHostToDevice, s));
        gemm_bf16(cb, d_wbf, d_xbf, d_out_embs, N_out, MG_VIS_LLM_D, MG_VIS_ADAPT_D);
        rmsnorm_f32_kernel<false><<<N_out, 256, 0, s>>>(d_out_embs, nullptr, d_out_embs, MG_VIS_LLM_D, MG_RMS_EPS);

        CUDA_CHECK(cudaStreamSynchronize(s));
        cublasDestroy(cb);
        for (void* p : allocs) cudaFree(p);
        return true;
    }
};
