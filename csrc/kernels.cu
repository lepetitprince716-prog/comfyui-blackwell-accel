#include "launchers.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace bw {
constexpr int threads = 256;
using B = __nv_bfloat16;
static_assert(sizeof(B) == 2);
// PyTorch supplies __CUDA_NO_BFLOAT16_CONVERSIONS__ to nvcc. Use explicit
// intrinsics so the rounding points do not depend on implicit operators.
__device__ inline float widen(float v) { return v; }
__device__ inline float widen(B v) { return __bfloat162float(v); }
template <class T> __device__ inline T narrow(float v);
template <> __device__ inline float narrow<float>(float v) { return v; }
template <> __device__ inline B narrow<B>(float v) { return __float2bfloat16_rn(v); }
template <class T, class U>
__global__ void epilogue(const T *base, T *out, int64_t total, int64_t dim, Slices s) {
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += int64_t(gridDim.x) * blockDim.x) {
        int64_t row = i / dim, col = i % dim;
        float acc = widen(base[i]);
        for (int j = 0; j < s.n; ++j) {
            int64_t k = col - s.start[j];
            if (k >= 0 && k < s.width[j]) {
                float product =
                    __fmul_rn(widen(static_cast<const U *>(s.ptr[j])[row * s.width[j] + k]), s.scale[j]);
                acc = __fadd_rn(acc, widen(narrow<U>(product)));
            }
        }
        out[i] = narrow<T>(acc);
    }
}

void launch_epilogue(const void *input, void *out, int64_t n, int64_t d, bool base_bf16, bool delta_bf16,
                     Slices s, cudaStream_t stream) {
    const unsigned grid =
        static_cast<unsigned>(1 + (n - 1) / threads < 65535 ? 1 + (n - 1) / threads : 65535);
    auto run = [&]<class T, class U>() {
        epilogue<T, U>
            <<<grid, threads, 0, stream>>>(static_cast<const T *>(input), static_cast<T *>(out), n, d, s);
    };
    if (base_bf16) {
        if (delta_bf16)
            run.template operator()<B, B>();
        else
            run.template operator()<B, float>();
    } else {
        if (delta_bf16)
            run.template operator()<float, B>();
        else
            run.template operator()<float, float>();
    }
}

template <class T, class M>
__global__ void rms_mod(const T *x, const T *w, const M *shift, const M *scale, T *out, int64_t n, int64_t d,
                        bool broadcast, float eps) {
    __shared__ float sums[threads];
    for (int64_t row = blockIdx.x; row < n; row += gridDim.x) {
        float sum = 0;
        for (int64_t col = threadIdx.x; col < d; col += threads) {
            float v = widen(x[row * d + col]);
            sum = __fadd_rn(sum, __fmul_rn(v, v));
        }
        sums[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned stride = threads / 2; stride; stride /= 2) {
            if (threadIdx.x < stride)
                sums[threadIdx.x] += sums[threadIdx.x + stride];
            __syncthreads();
        }
        float inv = rsqrtf(sums[0] / float(d) + eps);
        for (int64_t col = threadIdx.x; col < d; col += threads) {
            int64_t i = row * d + col, j = (broadcast ? 0 : row * d) + col;
            T norm = narrow<T>(__fmul_rn(__fmul_rn(widen(x[i]), inv), widen(w[col])));
            T mul = narrow<T>(__fadd_rn(1.f, widen(narrow<T>(widen(scale[j])))));
            T mod = narrow<T>(__fmul_rn(widen(norm), widen(mul)));
            out[i] = narrow<T>(__fadd_rn(widen(mod), widen(narrow<T>(widen(shift[j])))));
        }
        __syncthreads();
    }
}

void launch_norm(const void *x, const void *w, const void *s, const void *m, void *out, int64_t n, int64_t d,
                 bool broadcast, bool x_bf16, bool mod_bf16, float eps, cudaStream_t stream) {
    const unsigned grid = static_cast<unsigned>(n < 65535 ? n : 65535);
    auto run = [&]<class T, class M>() {
        rms_mod<<<grid, threads, 0, stream>>>(static_cast<const T *>(x), static_cast<const T *>(w),
                                              static_cast<const M *>(s), static_cast<const M *>(m),
                                              static_cast<T *>(out), n, d, broadcast, eps);
    };
    if (x_bf16) {
        if (mod_bf16)
            run.template operator()<B, B>();
        else
            run.template operator()<B, float>();
    } else {
        if (mod_bf16)
            run.template operator()<float, B>();
        else
            run.template operator()<float, float>();
    }
}
} // namespace bw
