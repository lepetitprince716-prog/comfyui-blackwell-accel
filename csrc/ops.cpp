#include <ATen/ATen.h>
#include <cmath>

namespace bw {
constexpr int meta_max_terms = 16;
inline bool supported(at::ScalarType t) { return t == at::kFloat || t == at::kBFloat16; }

inline void check_qkv(const at::Tensor &base, at::TensorList updates, at::IntArrayRef starts,
                      at::ArrayRef<double> scales, at::ScalarType branch) {
    TORCH_CHECK(base.layout() == at::kStrided && base.dim() >= 1 && supported(base.scalar_type()),
                "expected strided FP32/BF16 base");
    TORCH_CHECK(!updates.empty() && updates.size() <= meta_max_terms && updates.size() == starts.size() &&
                    starts.size() == scales.size(),
                "invalid epilogue arity");
    for (size_t i = 0; i < updates.size(); ++i) {
        const auto &u = updates[i];
        TORCH_CHECK(u.layout() == at::kStrided && u.device() == base.device() && u.scalar_type() == branch &&
                        u.dim() == base.dim(),
                    "wrong update type or device");
        TORCH_CHECK(u.sym_sizes().slice(0, u.dim() - 1) == base.sym_sizes().slice(0, base.dim() - 1),
                    "mismatched leading dimensions");
        TORCH_CHECK(starts[i] >= 0 && u.sym_size(-1) > 0 && base.sym_size(-1) - u.sym_size(-1) >= starts[i] &&
                        std::isfinite(scales[i]),
                    "invalid slice or scale");
    }
}

inline void check_norm(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s, const at::Tensor &m,
                       double eps) {
    TORCH_CHECK(x.dim() == 2 && x.sym_size(1) > 0 && supported(x.scalar_type()) && w.dim() == 1 &&
                    w.sym_size(0) == x.sym_size(1) && w.scalar_type() == x.scalar_type(),
                "expected x[N,D], weight[D]");
    TORCH_CHECK(s.dim() == 2 && m.sym_sizes() == s.sym_sizes() && s.sym_size(1) == x.sym_size(1) &&
                    (s.sym_size(0) == 1 || s.sym_size(0) == x.sym_size(0)) && supported(s.scalar_type()) &&
                    m.scalar_type() == s.scalar_type(),
                "expected matching modulation [1|N,D]");
    for (const auto &t : {x, w, s, m})
        TORCH_CHECK(t.layout() == at::kStrided && t.device() == x.device(), "wrong layout/device");
    TORCH_CHECK(std::isfinite(eps) && eps >= 0, "invalid epsilon");
}
} // namespace bw
#include <torch/library.h>

namespace {
template <at::ScalarType branch>
at::Tensor qkv_meta(const at::Tensor &base, at::TensorList u, at::IntArrayRef starts,
                    at::ArrayRef<double> scales) {
    bw::check_qkv(base, u, starts, scales, branch);
    return at::empty_like(base, base.options(), at::MemoryFormat::Contiguous);
}
at::Tensor norm_meta(const at::Tensor &x, const at::Tensor &w, const at::Tensor &s, const at::Tensor &m,
                     double eps) {
    bw::check_norm(x, w, s, m, eps);
    return at::empty_like(x, x.options(), at::MemoryFormat::Contiguous);
}
} // namespace

TORCH_LIBRARY(blackwell_accel, m) {
    m.def("fused_qkv_lora_epilogue_fp32(Tensor base, Tensor[] updates, int[] starts, float[] scales) -> "
          "Tensor");
    m.def("fused_qkv_lora_epilogue_bf16(Tensor base, Tensor[] updates, int[] starts, float[] scales) -> "
          "Tensor");
    m.def("fused_h3_rms_modulate(Tensor x, Tensor weight, Tensor shift, Tensor scale, float eps) -> Tensor");
}
TORCH_LIBRARY_IMPL(blackwell_accel, Meta, m) {
    m.impl("fused_qkv_lora_epilogue_fp32", qkv_meta<at::kFloat>);
    m.impl("fused_qkv_lora_epilogue_bf16", qkv_meta<at::kBFloat16>);
    m.impl("fused_h3_rms_modulate", norm_meta);
}

#ifdef BLACKWELL_WITH_CUDA
#include "launchers.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace bw {
static_assert(max_terms == meta_max_terms);
template <at::ScalarType branch>
at::Tensor qkv(const at::Tensor &base, at::TensorList updates, at::IntArrayRef starts,
               at::ArrayRef<double> scales) {
    check_qkv(base, updates, starts, scales, branch);
    const c10::cuda::CUDAGuard guard(base.device());
    auto stream = c10::cuda::getCurrentCUDAStream(base.get_device());
    auto in = base.contiguous(), out = at::empty_like(in);
    if (!out.numel())
        return out;
    Slices s{};
    s.n = static_cast<int>(updates.size());
    std::vector<at::Tensor> keep;
    for (int j = 0; j < s.n; ++j) {
        keep.push_back(updates[j].contiguous());
        s.ptr[j] = keep.back().const_data_ptr();
        s.start[j] = starts[j];
        s.width[j] = updates[j].size(-1);
        s.scale[j] = float(scales[j]);
    }
    launch_epilogue(in.const_data_ptr(), out.mutable_data_ptr(), in.numel(), in.size(-1),
                    in.scalar_type() == at::kBFloat16, branch == at::kBFloat16, s, stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
at::Tensor norm(const at::Tensor &input, const at::Tensor &weight, const at::Tensor &shift,
                const at::Tensor &scale, double eps) {
    check_norm(input, weight, shift, scale, eps);
    const c10::cuda::CUDAGuard guard(input.device());
    auto stream = c10::cuda::getCurrentCUDAStream(input.get_device());
    auto x = input.contiguous(), w = weight.contiguous(), s = shift.contiguous(), m = scale.contiguous();
    auto out = at::empty_like(x);
    if (!out.numel())
        return out;
    launch_norm(x.const_data_ptr(), w.const_data_ptr(), s.const_data_ptr(), m.const_data_ptr(),
                out.mutable_data_ptr(), x.size(0), x.size(1), s.size(0) == 1,
                x.scalar_type() == at::kBFloat16, s.scalar_type() == at::kBFloat16, float(eps), stream);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace bw
TORCH_LIBRARY_IMPL(blackwell_accel, CUDA, m) {
    m.impl("fused_qkv_lora_epilogue_fp32", bw::qkv<at::kFloat>);
    m.impl("fused_qkv_lora_epilogue_bf16", bw::qkv<at::kBFloat16>);
    m.impl("fused_h3_rms_modulate", bw::norm);
}
#endif
