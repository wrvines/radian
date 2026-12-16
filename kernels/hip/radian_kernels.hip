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
