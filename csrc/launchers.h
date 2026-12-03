#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

namespace bw {
constexpr int max_terms = 16;
struct Slices {
    const void *ptr[max_terms];
    int64_t start[max_terms], width[max_terms];
    float scale[max_terms];
    int n;
};
void launch_epilogue(const void *, void *, int64_t, int64_t, bool, bool, Slices, cudaStream_t);
void launch_norm(const void *, const void *, const void *, const void *, void *, int64_t, int64_t, bool, bool,
                 bool, float, cudaStream_t);
} // namespace bw
