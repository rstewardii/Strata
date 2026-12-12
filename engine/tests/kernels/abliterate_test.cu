// tests/kernels/abliterate_test.cu - the rank-2 output projection against a CPU reference, and the adapter
// loader's refusals on synthetic GGUFs.  No model and no network: the parity data are two small host vectors,
// and each loader case writes a temporary GGUF with tests/core/gguf_fixture.hpp.
#include "gguf_fixture.hpp"
#include "strata/kernels/abliterate.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

/// The projection the kernel implements: p = B^T y, then y -= strength * B p.  Double accumulation so the
/// reference is not itself a second source of float error.
std::vector<float> project(const std::vector<float>& y, const float* b, int out_dim, int rank, float strength) {
    std::vector<double> p((size_t) rank, 0.0);
    for (int k = 0; k < rank; ++k)
        for (int d = 0; d < out_dim; ++d) p[(size_t) k] += (double) y[(size_t) d] * (double) b[(size_t) d * rank + k];
    std::vector<float> r = y;
    for (int d = 0; d < out_dim; ++d) {
        double s = 0.0;
        for (int k = 0; k < rank; ++k) s += p[(size_t) k] * (double) b[(size_t) d * rank + k];
        r[(size_t) d] = (float) ((double) y[(size_t) d] - (double) strength * s);
    }
    return r;
}

void test_dense_projection() {
    using namespace strata::kernels;
    constexpr int kOut = 64, kRank = 2, kRows = 3;
    std::vector<float> b((size_t) kOut * kRank), y((size_t) kRows * kOut);
    for (size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.17f * (float) i);
    for (size_t i = 0; i < y.size(); ++i) y[i] = std::cos(0.11f * (float) i);

    float* db = nullptr;
    float* dy = nullptr;
    cuda_ok(cudaMalloc((void**) &db, b.size() * sizeof(float)), "malloc b");
    cuda_ok(cudaMalloc((void**) &dy, y.size() * sizeof(float)), "malloc y");
    cuda_ok(cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "copy b");
    cuda_ok(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "copy y");

    AblateModule m;
    m.b = db;
    m.out_dim = kOut;
    m.rank = kRank;
    abliterate_apply(dy, kOut, m, nullptr, nullptr, kRows, 1.5f, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "dense sync");

    std::vector<float> got(y.size());
    cuda_ok(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "dense back");
    for (int r = 0; r < kRows; ++r) {
        const std::vector<float> row(y.begin() + (size_t) r * kOut, y.begin() + (size_t) (r + 1) * kOut);
        const std::vector<float> want = project(row, b.data(), kOut, kRank, 1.5f);
        for (int d = 0; d < kOut; ++d)
            CHECK(std::fabs(got[(size_t) r * kOut + d] - want[(size_t) d]) <=
                  1e-4f * (1.0f + std::fabs(want[(size_t) d])));
    }

    // strength 0 is the exact no-op the engine documents (the stock model, bit for bit).
    cuda_ok(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "reset y");
    abliterate_apply(dy, kOut, m, nullptr, nullptr, kRows, 0.0f, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "zero sync");
    std::vector<float> unchanged(y.size());
    cuda_ok(cudaMemcpy(unchanged.data(), dy, unchanged.size() * sizeof(float), cudaMemcpyDeviceToHost), "zero back");
    for (size_t i = 0; i < y.size(); ++i) CHECK(unchanged[i] == y[i]);

    cudaFree(dy);
    cudaFree(db);
}

void test_expert_projection() {
    using namespace strata::kernels;
    constexpr int kOut = 48, kRank = 2, kRows = 3, kExperts = 2;
    const int32_t ids[kRows] = {1, 0, 1};
    std::vector<float> b((size_t) kExperts * kOut * kRank), y((size_t) kRows * kOut);
    for (size_t i = 0; i < b.size(); ++i) b[i] = std::sin(0.07f * (float) i);
    for (size_t i = 0; i < y.size(); ++i) y[i] = std::cos(0.13f * (float) i);

    float* db = nullptr;
    float* dy = nullptr;
    int32_t* dids = nullptr;
    cuda_ok(cudaMalloc((void**) &db, b.size() * sizeof(float)), "malloc expert b");
    cuda_ok(cudaMalloc((void**) &dy, y.size() * sizeof(float)), "malloc expert y");
    cuda_ok(cudaMalloc((void**) &dids, sizeof(ids)), "malloc expert ids");
    cuda_ok(cudaMemcpy(db, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice), "copy expert b");
    cuda_ok(cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice), "copy expert y");
    cuda_ok(cudaMemcpy(dids, ids, sizeof(ids), cudaMemcpyHostToDevice), "copy expert ids");

    AblateModule m;
    m.b = db;
    m.out_dim = kOut;
    m.rank = kRank;
    m.stride = kOut * kRank;
    abliterate_apply(dy, kOut, m, nullptr, dids, kRows, 1.5f, nullptr);
    cuda_ok(cudaDeviceSynchronize(), "expert sync");

    std::vector<float> got(y.size());
    cuda_ok(cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "expert back");
    for (int r = 0; r < kRows; ++r) {
        const float* be = b.data() + (size_t) ids[r] * kOut * kRank;
        const std::vector<float> row(y.begin() + (size_t) r * kOut, y.begin() + (size_t) (r + 1) * kOut);
        const std::vector<float> want = project(row, be, kOut, kRank, 1.5f);
        for (int d = 0; d < kOut; ++d)
            CHECK(std::fabs(got[(size_t) r * kOut + d] - want[(size_t) d]) <=
                  1e-4f * (1.0f + std::fabs(want[(size_t) d])));
    }

    cudaFree(dids);
    cudaFree(dy);
    cudaFree(db);
}

/// The four bytes at `at` as the float the fixture wrote there (the payload is a byte pattern, not numeric
/// values, so the expectation has to read it the same way the loader does).
float pattern_float(uint8_t seed, uint64_t byte_at) {
    uint8_t bytes[4] = {fixture::pattern(seed, byte_at), fixture::pattern(seed, byte_at + 1),
                        fixture::pattern(seed, byte_at + 2), fixture::pattern(seed, byte_at + 3)};
    float f = 0.0f;
    std::memcpy(&f, bytes, sizeof(f));
    return f;
}

std::filesystem::path write_adapter(const char* name, const std::vector<fixture::Tensor>& tensors) {
    const std::filesystem::path p = std::filesystem::temp_directory_path() / name;
    std::filesystem::remove(p);
    fixture::write(p, {fixture::str("general.architecture", "qwen4exp")}, tensors);
    return p;
}

void expect_refusal(const std::filesystem::path& p, const char* needle) {
    using namespace strata::kernels;
    std::string summary, err;
    CHECK(!abliterate_load(p.string(), 12, 64, 2, summary, err));
    CHECK(!abliterate_loaded());
    CHECK(err.find(needle) != std::string::npos);
    abliterate_free();
    std::filesystem::remove(p);
}

void test_loader() {
    using namespace strata::kernels;
    std::string summary, err;

    {
        const std::filesystem::path p = write_adapter(
            "strata-abliterate-good.gguf",
            {{"blk.8.ssm_out.weight.lora_b", {2, 64}, 0, 7},
             {"blk.8.ffn_down_exps.weight.lora_b", {2, 64, 2}, 0, 9}});
        CHECK(abliterate_load(p.string(), 12, 64, 2, summary, err));
        CHECK(abliterate_loaded());
        CHECK(!summary.empty());

        const AblateModule* dense = abliterate_module(8, AblateSite::kSsmOut);
        CHECK(dense != nullptr);
        if (dense) {
            CHECK(dense->out_dim == 64 && dense->rank == 2 && dense->stride == 0);
            // source [r, o] -> [-source / 1.5] at [o, r]
            float got = 0.0f;
            cuda_ok(cudaMemcpy(&got, dense->b, sizeof(float), cudaMemcpyDeviceToHost), "read dense 0");
            const float want = -pattern_float(7, 0) / 1.5f;
            if (std::isfinite(want)) CHECK(std::fabs(got - want) <= 1e-6f * (1.0f + std::fabs(want)));
            cuda_ok(cudaMemcpy(&got, dense->b + 2, sizeof(float), cudaMemcpyDeviceToHost), "read dense 2");
            const float want2 = -pattern_float(7, 2 * sizeof(float)) / 1.5f;
            if (std::isfinite(want2)) CHECK(std::fabs(got - want2) <= 1e-6f * (1.0f + std::fabs(want2)));
        }

        const AblateModule* experts = abliterate_module(8, AblateSite::kExperts);
        CHECK(experts != nullptr);
        if (experts) {
            CHECK(experts->out_dim == 64 && experts->rank == 2 && experts->stride == 128);
            float got = 0.0f;
            cuda_ok(cudaMemcpy(&got, experts->b + 128, sizeof(float), cudaMemcpyDeviceToHost), "read expert 1");
            const float want = -pattern_float(9, (uint64_t) 128 * sizeof(float)) / 1.5f;
            if (std::isfinite(want)) CHECK(std::fabs(got - want) <= 1e-6f * (1.0f + std::fabs(want)));
        }

        abliterate_free();
        std::filesystem::remove(p);
    }

    // A file that names none of the four sites must be refused, not served as stock weights.
    {
        const std::filesystem::path p = write_adapter(
            "strata-abliterate-no-sites.gguf", {{"blk.8.output.weight", {2, 64}, 0, 1}});
        expect_refusal(p, "names none");
    }
    // Rank outside 1..8.
    {
        const std::filesystem::path p = write_adapter(
            "strata-abliterate-rank.gguf", {{"blk.8.ssm_out.weight.lora_b", {9, 64}, 0, 1}});
        expect_refusal(p, "rank");
    }
    // Output width other than the model's.
    {
        const std::filesystem::path p = write_adapter(
            "strata-abliterate-width.gguf", {{"blk.8.ssm_out.weight.lora_b", {2, 32}, 0, 1}});
        expect_refusal(p, "width");
    }
    // Expert count other than the model's.
    {
        const std::filesystem::path p = write_adapter(
            "strata-abliterate-experts.gguf", {{"blk.8.ffn_down_exps.weight.lora_b", {2, 64, 3}, 0, 1}});
        expect_refusal(p, "experts");
    }
    // A non-F32 tensor is a LoRA file written by a different tool; the loader says so instead of reinterpreting bytes.
    {
        const std::filesystem::path p = write_adapter(
            "strata-abliterate-f16.gguf", {{"blk.8.ssm_out.weight.lora_b", {2, 64}, 1, 1}});
        expect_refusal(p, "F32");
    }
    // A path that does not exist.
    {
        const std::filesystem::path p = std::filesystem::temp_directory_path() / "strata-abliterate-absent.gguf";
        std::filesystem::remove(p);
        expect_refusal(p, "cannot read");
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::fprintf(stderr, "SKIPPED: no CUDA device\n");
        return 77;
    }
    test_dense_projection();
    test_expert_projection();
    test_loader();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
