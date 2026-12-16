#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

// Radian Tier 1 (RDNA 2 / RDNA 3 / RDNA 4) Wave32 HIP Kernel Suite.
// Compiled per target ISA (`gfx1030`, `gfx1031`, `gfx1100`, `gfx1200`, `gfx1201`, etc.)
// via `hipcc --genco` and loaded dynamically at runtime via `hipModuleLoad`.

static __device__ __forceinline__ float rad_f16_to_f32(uint16_t bits) {
    union {
        uint16_t u;
        __half h;
    } cvt;
    cvt.u = bits;
    return __half2float(cvt.h);
}

static __device__ __forceinline__ float rad_bf16_to_f32(uint16_t bits) {
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = static_cast<uint32_t>(bits) << 16;
    return cvt.f;
}

static __device__ __forceinline__ uint16_t rad_load_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static __device__ __forceinline__ uint32_t rad_load_u32_unaligned(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

static __device__ __forceinline__ float wave32_reduce_sum(float val) {
    val += __shfl_down(val, 16, 32);
    val += __shfl_down(val, 8, 32);
    val += __shfl_down(val, 4, 32);
    val += __shfl_down(val, 2, 32);
    val += __shfl_down(val, 1, 32);
    return val;
}

static __device__ __forceinline__ void get_scale_min_k4(
    int j, const uint8_t* scales, uint8_t& sc, uint8_t& mn
) {
    if (j < 4) {
        sc = scales[j] & 63;
        mn = scales[j + 4] & 63;
    } else {
        sc = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

// ---------------------------------------------------------------------------
// Elementwise & Normalization Kernels
// ---------------------------------------------------------------------------

// Single-block RMSNorm (launch: grid=(1), block=(256)).
extern "C" __global__ void radian_rmsnorm_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    int n,
    float eps
) {
    __shared__ float s_sum[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    float partial = 0.0f;
    for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
        float v = x[i];
        partial += v * v;
    }
    partial = wave32_reduce_sum(partial);
    if (lane == 0) {
        s_sum[wave] = partial;
    }
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        int num_waves = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < num_waves; ++w) {
            total += s_sum[w];
        }
        inv_rms = rsqrtf(total / static_cast<float>(n) + eps);
    }
    __syncthreads();

    const float scale = inv_rms;
    for (int i = tid; i < n; i += static_cast<int>(blockDim.x)) {
        out[i] = x[i] * scale * weight[i];
    }
}

// Per-head RMSNorm (Qwen3 QK-Norm). Launch: grid=(num_heads), block=(64).
extern "C" __global__ void radian_head_rmsnorm_f32(
    float* __restrict__ vec,
    const float* __restrict__ weight,
    int head_dim,
    float eps
) {
    __shared__ float s_sum[4];
    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    float* hvec = vec + head * head_dim;

    float partial = 0.0f;
    for (int i = tid; i < head_dim; i += static_cast<int>(blockDim.x)) {
        float v = hvec[i];
        partial += v * v;
    }
    partial = wave32_reduce_sum(partial);
    if (lane == 0) {
        s_sum[wave] = partial;
    }
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        int num_waves = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < num_waves; ++w) {
            total += s_sum[w];
        }
        inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float scale = inv_rms;
    for (int i = tid; i < head_dim; i += static_cast<int>(blockDim.x)) {
        hvec[i] = hvec[i] * scale * weight[i];
    }
}

extern "C" __global__ void radian_add_f32(
    float* __restrict__ dst,
    const float* __restrict__ rhs,
    int n
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] += rhs[i];
    }
}

extern "C" __global__ void radian_silu_mul_f32(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        gate[i] = (g * sig) * up[i];
    }
}

// In-place RoPE (Llama interleaved or Qwen/NeoX split-half).
// Launch: grid=(num_heads), block=(head_dim / 2).
extern "C" __global__ void radian_rope_f32(
    float* __restrict__ vec,
    int head_dim,
    int pos,
    float rope_theta,
    int neox_style
) {
    const int head = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    const int half = head_dim >> 1;
    if (i >= half) {
        return;
    }
    float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float sin_a = sinf(angle);
    float cos_a = cosf(angle);

    int base = head * head_dim;
    int idx0 = neox_style ? (base + i) : (base + 2 * i);
    int idx1 = neox_style ? (base + i + half) : (base + 2 * i + 1);
    float v0 = vec[idx0];
    float v1 = vec[idx1];
    vec[idx0] = v0 * cos_a - v1 * sin_a;
    vec[idx1] = v0 * sin_a + v1 * cos_a;
}

extern "C" __global__ void radian_kv_store_f32(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int pos,
    int kv_dim
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < kv_dim) {
        const size_t dst = static_cast<size_t>(pos) * static_cast<size_t>(kv_dim) + i;
        k_cache[dst] = k[i];
        v_cache[dst] = v[i];
    }
}

// ---------------------------------------------------------------------------
// Wave32 Quantized & Floating-Point Decode GEMV Kernels
// Launch convention: block=(128) [4 Wave32s = 4 rows/block], grid=((rows + 3) / 4)
// ---------------------------------------------------------------------------

extern "C" __global__ void radian_gemv_f32(
    float* __restrict__ out,
    const float* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const float* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(cols);
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += wrow[c] * x[c];
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

extern "C" __global__ void radian_gemv_f16(
    float* __restrict__ out,
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const uint16_t* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(cols);
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += rad_f16_to_f32(wrow[c]) * x[c];
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

extern "C" __global__ void radian_gemv_bf16(
    float* __restrict__ out,
    const uint16_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const uint16_t* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(cols);
    float acc = 0.0f;
    for (int c = lane; c < cols; c += 32) {
        acc += rad_bf16_to_f32(wrow[c]) * x[c];
    }
    acc = wave32_reduce_sum(acc);
    if (lane == 0) {
        out[row] = acc;
    }
}

extern "C" __global__ void radian_gemv_q4_0(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 18;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const float* xb = x + (b << 5);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint8_t byte = qs[j];
            float lo = static_cast<float>(static_cast<int>(byte & 0x0f) - 8);
            float hi = static_cast<float>(static_cast<int>(byte >> 4) - 8);
            acc += lo * xb[j] + hi * xb[j + 16];
        }
        total += acc * d;
    }
    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

extern "C" __global__ void radian_gemv_q5_0(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 22;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 22;
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const uint32_t qh = rad_load_u32_unaligned(blk + 2);
        const uint8_t* qs = blk + 6;
        const float* xb = x + (b << 5);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int xh0 = static_cast<int>(((qh >> j) & 1u) << 4);
            int xh1 = static_cast<int>(((qh >> (j + 16)) & 1u) << 4);
            float x0 = static_cast<float>((static_cast<int>(qs[j] & 0x0f) | xh0) - 16);
            float x1 = static_cast<float>((static_cast<int>(qs[j] >> 4) | xh1) - 16);
            acc += x0 * xb[j] + x1 * xb[j + 16];
        }
        total += acc * d;
    }
    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

extern "C" __global__ void radian_gemv_q8_0(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 34;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + (b << 5);
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            acc += static_cast<float>(qs[j]) * xb[j];
        }
        total += acc * d;
    }
    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

extern "C" __global__ void radian_gemv_q4_k(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 144;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 144;
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const float dmin = rad_f16_to_f32(rad_load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;
        const float* xb = x + (b << 8);

        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2, scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
            const float d1 = d * static_cast<float>(sc1);
            const float min1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float min2 = dmin * static_cast<float>(m2);

            const uint8_t* qg = qs + g * 32;
            const float* xg = xb + g * 64;
            float sum_q1 = 0.0f, sum_x1 = 0.0f;
            float sum_q2 = 0.0f, sum_x2 = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                uint8_t byte = qg[l];
                float x1 = xg[l];
                float x2 = xg[32 + l];
                sum_q1 += static_cast<float>(byte & 0x0f) * x1;
                sum_x1 += x1;
                sum_q2 += static_cast<float>(byte >> 4) * x2;
                sum_x2 += x2;
            }
            total += d1 * sum_q1 - min1 * sum_x1 + d2 * sum_q2 - min2 * sum_x2;
        }
    }
    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

extern "C" __global__ void radian_gemv_q5_k(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 176;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 176;
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const float dmin = rad_f16_to_f32(rad_load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        const float* xb = x + (b << 8);

        uint8_t u1 = 1;
        uint8_t u2 = 2;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2, scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
            const float d1 = d * static_cast<float>(sc1);
            const float min1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float min2 = dmin * static_cast<float>(m2);

            const uint8_t* qg = qs + g * 32;
            const float* xg = xb + g * 64;
            float sum_q1 = 0.0f, sum_x1 = 0.0f;
            float sum_q2 = 0.0f, sum_x2 = 0.0f;
            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                uint8_t ql = qg[l];
                int h1 = (qh[l] & u1) ? 16 : 0;
                int h2 = (qh[l] & u2) ? 16 : 0;
                float x1 = xg[l];
                float x2 = xg[32 + l];
                sum_q1 += static_cast<float>(static_cast<int>(ql & 0x0f) + h1) * x1;
                sum_x1 += x1;
                sum_q2 += static_cast<float>(static_cast<int>(ql >> 4) + h2) * x2;
                sum_x2 += x2;
            }
            total += d1 * sum_q1 - min1 * sum_x1 + d2 * sum_q2 - min2 * sum_x2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

extern "C" __global__ void radian_gemv_q6_k(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 210;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk + 208));
        const float* xb = x + (b << 8);

        float blk_sum = 0.0f;
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qlh = ql + half * 64;
            const uint8_t* qhh = qh + half * 32;
            const int8_t* sch = scales + half * 8;
            const float* xh = xb + half * 128;

            #pragma unroll
            for (int l = 0; l < 32; ++l) {
                int is = l >> 4;
                int q1 = (static_cast<int>(qlh[l] & 0x0f) | (static_cast<int>(qhh[l] & 0x03) << 4)) - 32;
                int q2 = (static_cast<int>(qlh[l + 32] & 0x0f) | (static_cast<int>((qhh[l] >> 2) & 0x03) << 4)) - 32;
                int q3 = (static_cast<int>(qlh[l] >> 4) | (static_cast<int>((qhh[l] >> 4) & 0x03) << 4)) - 32;
                int q4 = (static_cast<int>(qlh[l + 32] >> 4) | (static_cast<int>((qhh[l] >> 6) & 0x03) << 4)) - 32;

                blk_sum += static_cast<float>(sch[is]) * static_cast<float>(q1) * xh[l];
                blk_sum += static_cast<float>(sch[is + 2]) * static_cast<float>(q2) * xh[l + 32];
                blk_sum += static_cast<float>(sch[is + 4]) * static_cast<float>(q3) * xh[l + 64];
                blk_sum += static_cast<float>(sch[is + 6]) * static_cast<float>(q4) * xh[l + 96];
            }
        }
        total += d * blk_sum;
    }
    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

// ---------------------------------------------------------------------------
// Unbounded-Context Flash-Style GQA Decode Kernel (Online Softmax in LDS)
// Launch: grid=(num_q_heads), block=(128) [4 Wave32s], supports head_dim <= 256
// ---------------------------------------------------------------------------

extern "C" __global__ void radian_gqa_decode_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    int seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    __shared__ float sq[256];
    __shared__ float wave_acc[4][256];
    __shared__ float wave_m[4];
    __shared__ float wave_l[4];

    const int qh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;
    const int kv_stride = num_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int d = tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
        sq[d] = q[qh * head_dim + d];
    }
    for (int d = lane; d < head_dim; d += 32) {
        wave_acc[wave][d] = 0.0f;
    }
    __syncthreads();

    float m_w = -1.0e30f;
    float l_w = 0.0f;

    for (int t = wave; t < seq_len; t += 4) {
        const size_t kv_off = static_cast<size_t>(t) * static_cast<size_t>(kv_stride) +
                              static_cast<size_t>(kvh) * static_cast<size_t>(head_dim);
        const float* kt = k_cache + kv_off;
        const float* vt = v_cache + kv_off;

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += sq[d] * kt[d];
        }
        dot = wave32_reduce_sum(dot) * scale;
        // Broadcast wave's scalar dot score from lane 0 to all 32 lanes.
        dot = __shfl(dot, 0, 32);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        for (int d = lane; d < head_dim; d += 32) {
            wave_acc[wave][d] = wave_acc[wave][d] * alpha + p * vt[d];
        }
        m_w = m_new;
    }

    if (lane == 0) {
        wave_m[wave] = m_w;
        wave_l[wave] = l_w;
    }
    __syncthreads();

    // Merge the 4 waves across head_dim using wave 0.
    if (wave == 0) {
        float m_global = -1.0e30f;
        for (int w = 0; w < 4; ++w) {
            if (wave_l[w] > 0.0f) {
                m_global = fmaxf(m_global, wave_m[w]);
            }
        }
        float weights[4];
        float l_global = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (wave_l[w] > 0.0f) {
                weights[w] = expf(wave_m[w] - m_global);
                l_global += wave_l[w] * weights[w];
            } else {
                weights[w] = 0.0f;
            }
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float sum = 0.0f;
            for (int w = 0; w < 4; ++w) {
                sum += wave_acc[w][d] * weights[w];
            }
            out[qh * head_dim + d] = sum * inv_l;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused Single-Step Gated DeltaNet Recurrent Update (One Head)
// Launch: grid=(1), block=(128), supports dv <= 256
// ---------------------------------------------------------------------------

extern "C" __global__ void radian_deltanet_step_f32(
    float* __restrict__ state,
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    int dk,
    int dv,
    float decay,
    float beta
) {
    const int j = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= dv) {
        return;
    }

    // Column j of S[dk, dv] is completely independent across threads!
    float pred = 0.0f;
    for (int i = 0; i < dk; ++i) {
        float s = state[i * dv + j] * decay;
        state[i * dv + j] = s;
        pred += s * k[i];
    }

    const float err = beta * (v[j] - pred);
    float o = 0.0f;
    for (int i = 0; i < dk; ++i) {
        float s = state[i * dv + j] + err * k[i];
        state[i * dv + j] = s;
        o += s * q[i];
    }
    out[j] = o;
}

// ---------------------------------------------------------------------------
// Phase 2: RDNA 2/3/4 dot4 (v_dot4_i32_i8 / v_dot4_i32_iu8) Quantized GEMV
// ---------------------------------------------------------------------------

struct BlockQ8_1 {
    float d;
    float s;
    int8_t qs[32];
};

static __device__ __forceinline__ int rad_dp4a(int a, int b, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#elif defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
      defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx906__)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
    int8_t a0 = static_cast<int8_t>(a & 0xff);
    int8_t a1 = static_cast<int8_t>((a >> 8) & 0xff);
    int8_t a2 = static_cast<int8_t>((a >> 16) & 0xff);
    int8_t a3 = static_cast<int8_t>((a >> 24) & 0xff);
    int8_t b0 = static_cast<int8_t>(b & 0xff);
    int8_t b1 = static_cast<int8_t>((b >> 8) & 0xff);
    int8_t b2 = static_cast<int8_t>((b >> 16) & 0xff);
    int8_t b3 = static_cast<int8_t>((b >> 24) & 0xff);
    return acc + static_cast<int>(a0) * static_cast<int>(b0) +
           static_cast<int>(a1) * static_cast<int>(b1) +
           static_cast<int>(a2) * static_cast<int>(b2) +
           static_cast<int>(a3) * static_cast<int>(b3);
#endif
}

static __device__ __forceinline__ float wave32_reduce_max(float val) {
    val = fmaxf(val, __shfl_down(val, 16, 32));
    val = fmaxf(val, __shfl_down(val, 8, 32));
    val = fmaxf(val, __shfl_down(val, 4, 32));
    val = fmaxf(val, __shfl_down(val, 2, 32));
    val = fmaxf(val, __shfl_down(val, 1, 32));
    return val;
}

static __device__ __forceinline__ int wave32_reduce_sum_i32(int val) {
    val += __shfl_down(val, 16, 32);
    val += __shfl_down(val, 8, 32);
    val += __shfl_down(val, 4, 32);
    val += __shfl_down(val, 2, 32);
    val += __shfl_down(val, 1, 32);
    return val;
}

// Quantize FP32 activation vector x[cols] into BlockQ8_1[cols / 32].
// Launch: grid=(cols / 32), block=(32).
extern "C" __global__ void radian_quantize_q8_1_f32(
    BlockQ8_1* __restrict__ out,
    const float* __restrict__ x,
    int cols
) {
    const int blk_idx = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int idx = (blk_idx << 5) + lane;
    const float val = (idx < cols) ? x[idx] : 0.0f;

    float amax = wave32_reduce_max(fabsf(val));
    amax = __shfl(amax, 0, 32);

    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = __float2int_rn(val * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int sum_q = wave32_reduce_sum_i32(q);

    BlockQ8_1* dst = out + blk_idx;
    dst->qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst->d = d;
        dst->s = d * static_cast<float>(sum_q);
    }
}

// Wave32 dot4 GEMV: Q4_0 weights x Q8_1 activations.
// Launch: block=(128) [4 Wave32s = 4 rows/block], grid=((rows + 3) / 4).
extern "C" __global__ void radian_gemv_q4_0_dot4(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 5;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 18;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
        const float d_w = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const uint8_t* qs = blk + 2;
        const BlockQ8_1* xb = x_q8 + b;
        const int* xq4 = reinterpret_cast<const int*>(xb->qs);

        int sum_i = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t raw4 = rad_load_u32_unaligned(qs + k * 4);
            int w_lo = static_cast<int>(raw4 & 0x0f0f0f0fu);
            int w_hi = static_cast<int>((raw4 >> 4) & 0x0f0f0f0fu);
            sum_i = rad_dp4a(w_lo, xq4[k], sum_i);
            sum_i = rad_dp4a(w_hi, xq4[k + 4], sum_i);
        }
        total += d_w * (xb->d * static_cast<float>(sum_i) - 8.0f * xb->s);
    }

    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

// Wave32 dot4 GEMV: Q4_K weights x Q8_1 activations.
// Launch: block=(128) [4 Wave32s = 4 rows/block], grid=((rows + 3) / 4).
extern "C" __global__ void radian_gemv_q4_k_dot4(
    float* __restrict__ out,
    const uint8_t* __restrict__ w,
    const BlockQ8_1* __restrict__ x_q8,
    int rows,
    int cols
) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave;
    if (row >= rows) {
        return;
    }

    const int num_blocks = cols >> 8;
    const size_t row_stride = static_cast<size_t>(num_blocks) * 144;
    const uint8_t* wrow = w + static_cast<size_t>(row) * row_stride;

    float total = 0.0f;
    for (int b = lane; b < num_blocks; b += 32) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 144;
        const float d = rad_f16_to_f32(rad_load_u16_unaligned(blk));
        const float dmin = rad_f16_to_f32(rad_load_u16_unaligned(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qs = blk + 16;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2, scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, scales, sc2, m2);
            const float d1 = d * static_cast<float>(sc1);
            const float min1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float min2 = dmin * static_cast<float>(m2);

            const uint8_t* qg = qs + g * 32;
            const BlockQ8_1* x1 = x_q8 + (b * 8 + g * 2);
            const BlockQ8_1* x2 = x_q8 + (b * 8 + g * 2 + 1);
            const int* x1_q4 = reinterpret_cast<const int*>(x1->qs);
            const int* x2_q4 = reinterpret_cast<const int*>(x2->qs);

            int acc1 = 0;
            int acc2 = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t raw4 = rad_load_u32_unaligned(qg + k * 4);
                int w_lo = static_cast<int>(raw4 & 0x0f0f0f0fu);
                int w_hi = static_cast<int>((raw4 >> 4) & 0x0f0f0f0fu);
                acc1 = rad_dp4a(w_lo, x1_q4[k], acc1);
                acc2 = rad_dp4a(w_hi, x2_q4[k], acc2);
            }
            total += d1 * (x1->d * static_cast<float>(acc1)) - min1 * x1->s +
                     d2 * (x2->d * static_cast<float>(acc2)) - min2 * x2->s;
        }
    }

    total = wave32_reduce_sum(total);
    if (lane == 0) {
        out[row] = total;
    }
}

// ---------------------------------------------------------------------------
// Phase 2: Hybrid Gated DeltaNet + MoE Kernels
// ---------------------------------------------------------------------------

// Depthwise causal conv1d step with rolling shift state and optional SiLU.
// Launch: grid=((channels + 255) / 256), block=(256).
extern "C" __global__ void radian_causal_conv1d_step_f32(
    float* __restrict__ out,
    float* __restrict__ conv_state,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int channels,
    int kernel_size,
    int apply_silu
) {
    const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= channels) {
        return;
    }
    const int hist_len = kernel_size - 1;
    const float* w = weight + static_cast<size_t>(c) * static_cast<size_t>(kernel_size);
    float acc = (bias != nullptr) ? bias[c] : 0.0f;

    if (hist_len > 0) {
        float* hist = conv_state + static_cast<size_t>(c) * static_cast<size_t>(hist_len);
        for (int k = 0; k < hist_len; ++k) {
            acc += hist[k] * w[k];
        }
        for (int k = 0; k < hist_len - 1; ++k) {
            hist[k] = hist[k + 1];
        }
        hist[hist_len - 1] = x[c];
    }
    acc += x[c] * w[kernel_size - 1];

    if (apply_silu != 0) {
        float sig = 1.0f / (1.0f + expf(-acc));
        acc *= sig;
    }
    out[c] = acc;
}

// Per-head L2 normalization in-place with optional scale.
// Launch: grid=(num_heads), block=(64).
extern "C" __global__ void radian_l2_norm_heads_f32(
    float* __restrict__ vec,
    int head_dim,
    float eps,
    float scale
) {
    __shared__ float s_sum[4];
    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    float* hvec = vec + static_cast<size_t>(head) * static_cast<size_t>(head_dim);

    float partial = 0.0f;
    for (int i = tid; i < head_dim; i += static_cast<int>(blockDim.x)) {
        float v = hvec[i];
        partial += v * v;
    }
    partial = wave32_reduce_sum(partial);
    if (lane == 0) {
        s_sum[wave] = partial;
    }
    __syncthreads();

    __shared__ float inv_norm;
    if (tid == 0) {
        float total = 0.0f;
        int num_waves = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < num_waves; ++w) {
            total += s_sum[w];
        }
        inv_norm = scale * rsqrtf(total + eps);
    }
    __syncthreads();

    const float mult = inv_norm;
    for (int i = tid; i < head_dim; i += static_cast<int>(blockDim.x)) {
        hvec[i] *= mult;
    }
}

// Multi-head fused single-step Gated DeltaNet recurrent update.
// Loads per-head q and k into LDS; each thread updates one column j of S[h, dk, dv].
// Launch: grid=(num_heads), block=(128), supports dk <= 256.
extern "C" __global__ void radian_deltanet_multihead_step_f32(
    float* __restrict__ states,
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ decays,
    const float* __restrict__ betas,
    int dk,
    int dv
) {
    __shared__ float sq[256];
    __shared__ float sk[256];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    const float* qh = q + static_cast<size_t>(h) * static_cast<size_t>(dk);
    const float* kh = k + static_cast<size_t>(h) * static_cast<size_t>(dk);
    const float* vh = v + static_cast<size_t>(h) * static_cast<size_t>(dv);
    float* oh = out + static_cast<size_t>(h) * static_cast<size_t>(dv);
    float* sh = states + static_cast<size_t>(h) * static_cast<size_t>(dk) * static_cast<size_t>(dv);

    for (int i = tid; i < dk; i += static_cast<int>(blockDim.x)) {
        sq[i] = qh[i];
        sk[i] = kh[i];
    }
    __syncthreads();

    const float decay = decays[h];
    const float beta = betas[h];

    for (int j = tid; j < dv; j += static_cast<int>(blockDim.x)) {
        float pred = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float s = sh[i * dv + j] * decay;
            sh[i * dv + j] = s;
            pred += s * sk[i];
        }
        const float err = beta * (vh[j] - pred);
        float o = 0.0f;
        for (int i = 0; i < dk; ++i) {
            float s = sh[i * dv + j] + err * sk[i];
            sh[i * dv + j] = s;
            o += s * sq[i];
        }
        oh[j] = o;
    }
}

// Per-head gated RMSNorm: out[h, i] = rmsnorm(x[h], w, eps)[i] * silu(gate[h, i]).
// Launch: grid=(num_heads), block=(64).
extern "C" __global__ void radian_gated_rmsnorm_f32(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ gate,
    const float* __restrict__ weight,
    int head_dim,
    float eps,
    int shared_head_weight
) {
    __shared__ float s_sum[4];
    const int head = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const size_t base = static_cast<size_t>(head) * static_cast<size_t>(head_dim);
    const float* xh = x + base;
    const float* gh = gate + base;
    float* oh = out + base;
    const float* wh = (shared_head_weight != 0) ? weight : (weight + base);

    float partial = 0.0f;
    for (int i = tid; i < head_dim; i += static_cast<int>(blockDim.x)) {
        float v = xh[i];
        partial += v * v;
    }
    partial = wave32_reduce_sum(partial);
    if (lane == 0) {
        s_sum[wave] = partial;
    }
    __syncthreads();

    __shared__ float inv_rms;
    if (tid == 0) {
        float total = 0.0f;
        int num_waves = static_cast<int>(blockDim.x) >> 5;
        for (int w = 0; w < num_waves; ++w) {
            total += s_sum[w];
        }
        inv_rms = rsqrtf(total / static_cast<float>(head_dim) + eps);
    }
    __syncthreads();

    const float scale = inv_rms;
    for (int i = tid; i < head_dim; i += static_cast<int>(blockDim.x)) {
        float g = gh[i];
        float silu_g = g / (1.0f + expf(-g));
        oh[i] = xh[i] * scale * wh[i] * silu_g;
    }
}

// Single-block MoE Top-K router (softmax or sigmoid + deterministic top-k + optional renorm).
// Launch: grid=(1), block=(256), supports num_experts <= 1024.
extern "C" __global__ void radian_moe_topk_f32(
    int* __restrict__ out_indices,
    float* __restrict__ out_weights,
    const float* __restrict__ logits,
    int num_experts,
    int top_k,
    int sigmoid_mode,
    int renormalize
) {
    __shared__ float s_scores[1024];
    const int tid = static_cast<int>(threadIdx.x);

    for (int e = tid; e < num_experts; e += static_cast<int>(blockDim.x)) {
        s_scores[e] = logits[e];
    }
    __syncthreads();

    if (tid == 0) {
        if (sigmoid_mode != 0) {
            for (int e = 0; e < num_experts; ++e) {
                s_scores[e] = 1.0f / (1.0f + expf(-s_scores[e]));
            }
        } else {
            float max_v = -1.0e30f;
            for (int e = 0; e < num_experts; ++e) {
                max_v = fmaxf(max_v, s_scores[e]);
            }
            float sum = 0.0f;
            for (int e = 0; e < num_experts; ++e) {
                float p = expf(s_scores[e] - max_v);
                s_scores[e] = p;
                sum += p;
            }
            float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            for (int e = 0; e < num_experts; ++e) {
                s_scores[e] *= inv;
            }
        }

        float top_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_idx = 0;
            float best_val = -1.0e30f;
            for (int e = 0; e < num_experts; ++e) {
                float v = s_scores[e];
                if (v > best_val) {
                    best_val = v;
                    best_idx = e;
                }
            }
            out_indices[k] = best_idx;
            out_weights[k] = best_val;
            top_sum += best_val;
            s_scores[best_idx] = -2.0e30f;
        }

        if (renormalize != 0 && top_sum > 0.0f) {
            float inv = 1.0f / top_sum;
            for (int k = 0; k < top_k; ++k) {
                out_weights[k] *= inv;
            }
        }
    }
}

// Scaled vector accumulation: dst[i] += alpha * src[i].
// Launch: grid=((n + 255) / 256), block=(256).
extern "C" __global__ void radian_axpy_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float alpha,
    int n
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        dst[i] += alpha * src[i];
    }
}

// ---------------------------------------------------------------------------
// Phase 2: HIP-Graph-Capture-Safe Dynamic-Position Decode Kernels
// step_params[0] = pos, step_params[1] = seq_len (updated in VRAM before replay)
// ---------------------------------------------------------------------------

extern "C" __global__ void radian_rope_dyn_f32(
    float* __restrict__ vec,
    int head_dim,
    const int* __restrict__ step_params,
    float rope_theta,
    int neox_style
) {
    const int head = static_cast<int>(blockIdx.x);
    const int i = static_cast<int>(threadIdx.x);
    const int half = head_dim >> 1;
    if (i >= half) {
        return;
    }
    const int pos = step_params[0];
    float freq = 1.0f / powf(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    float angle = static_cast<float>(pos) * freq;
    float sin_a = sinf(angle);
    float cos_a = cosf(angle);

    int base = head * head_dim;
    int idx0 = neox_style ? (base + i) : (base + 2 * i);
    int idx1 = neox_style ? (base + i + half) : (base + 2 * i + 1);
    float v0 = vec[idx0];
    float v1 = vec[idx1];
    vec[idx0] = v0 * cos_a - v1 * sin_a;
    vec[idx1] = v0 * sin_a + v1 * cos_a;
}

extern "C" __global__ void radian_kv_store_dyn_f32(
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int* __restrict__ step_params,
    int kv_dim
) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < kv_dim) {
        const int pos = step_params[0];
        const size_t dst = static_cast<size_t>(pos) * static_cast<size_t>(kv_dim) + i;
        k_cache[dst] = k[i];
        v_cache[dst] = v[i];
    }
}

extern "C" __global__ void radian_gqa_decode_dyn_f32(
    float* __restrict__ out,
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int* __restrict__ step_params,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    __shared__ float sq[256];
    __shared__ float wave_acc[4][256];
    __shared__ float wave_m[4];
    __shared__ float wave_l[4];

    const int seq_len = step_params[1];
    const int qh = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;

    const int group_size = num_q_heads / num_kv_heads;
    const int kvh = qh / group_size;
    const int kv_stride = num_kv_heads * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int d = tid; d < head_dim; d += static_cast<int>(blockDim.x)) {
        sq[d] = q[qh * head_dim + d];
    }
    for (int d = lane; d < head_dim; d += 32) {
        wave_acc[wave][d] = 0.0f;
    }
    __syncthreads();

    float m_w = -1.0e30f;
    float l_w = 0.0f;

    for (int t = wave; t < seq_len; t += 4) {
        const size_t kv_off = static_cast<size_t>(t) * static_cast<size_t>(kv_stride) +
                              static_cast<size_t>(kvh) * static_cast<size_t>(head_dim);
        const float* kt = k_cache + kv_off;
        const float* vt = v_cache + kv_off;

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += sq[d] * kt[d];
        }
        dot = wave32_reduce_sum(dot) * scale;
        dot = __shfl(dot, 0, 32);

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        for (int d = lane; d < head_dim; d += 32) {
            wave_acc[wave][d] = wave_acc[wave][d] * alpha + p * vt[d];
        }
        m_w = m_new;
    }

    if (lane == 0) {
        wave_m[wave] = m_w;
        wave_l[wave] = l_w;
    }
    __syncthreads();

    if (wave == 0) {
        float m_global = -1.0e30f;
        for (int w = 0; w < 4; ++w) {
            if (wave_l[w] > 0.0f) {
                m_global = fmaxf(m_global, wave_m[w]);
            }
        }
        float weights[4];
        float l_global = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (wave_l[w] > 0.0f) {
                weights[w] = expf(wave_m[w] - m_global);
                l_global += wave_l[w] * weights[w];
            } else {
                weights[w] = 0.0f;
            }
        }
        float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float sum = 0.0f;
            for (int w = 0; w < 4; ++w) {
                sum += wave_acc[w][d] * weights[w];
            }
            out[qh * head_dim + d] = sum * inv_l;
        }
    }
}
