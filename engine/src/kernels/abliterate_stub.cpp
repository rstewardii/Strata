// src/kernels/abliterate_stub.cpp - no-op implementation of strata/kernels/abliterate.hpp for backends that do not
// compile src/kernels/cuda/abliterate.cu (Metal, SYCL, CPU-only).  A load is refused rather than silently ignored:
// a user who asked for an ablation on such a build must not be served stock weights instead.
#include "strata/kernels/abliterate.hpp"

namespace strata::kernels {

bool abliterate_load(const std::string&, int64_t, int64_t, int64_t, std::string&, std::string& err) {
    err = "abliterate: --abliterate is only supported on CUDA/HIP builds";
    return false;
}

void abliterate_free() {}
bool abliterate_loaded() { return false; }
void abliterate_set_strength(float) {}
float abliterate_strength() { return 1.5f; }

const AblateModule* abliterate_module(int64_t, AblateSite) { return nullptr; }

void abliterate_apply(float*, int64_t, const AblateModule&, const int32_t*, const int32_t*, int64_t, float, void*) {}

void abliterate_rows(float*, int64_t, const AblateModule&, const int32_t*, const int32_t*, int64_t, float, void*) {}

}  // namespace strata::kernels
