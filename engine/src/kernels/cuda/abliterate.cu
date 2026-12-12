// src/kernels/cuda/abliterate.cu - runtime refusal-subspace ablation (see strata/kernels/abliterate.hpp).
//
// The adapter stores `lora_b = -1.5 * B`, so the published edit `W' = W - 1.5 B B^T W` is applied here as
//     y -= strength * B (B^T y),   B = -lora_b / 1.5,   strength = 1.5 by default,
// on the projection's output.  `lora_a` is deliberately not read: it is the quant- and checkpoint-specific half
// (B^T W) that only a weight-space bake needs, and using it here would tie the edit to the weights the adapter
// was derived from instead of the ones being served.
#include "strata/kernels/abliterate.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kMaxRank = 8;
constexpr int kGgufF32 = 0;
constexpr float kPublishedScale = 1.5f;   // lora_b = -1.5 * B

struct Store {
    bool loaded = false;
    float strength = kPublishedScale;
    int64_t n_layers = 0;
    std::vector<AblateModule> mods;   // n_layers * (int) AblateSite::kCount
    float* arena = nullptr;
    size_t arena_floats = 0;
};

Store& store() {
    static Store s;
    return s;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "abliterate: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// One block per edited row.  The block reduces B^T y over the row (warp shuffles, then one shared slot per warp)
// and applies y -= strength * B (B^T y).  Both passes read B in [out_dim, rank] order, which is the layout the
// loader writes; the 2,048-wide row is read twice and written once, 2 * 8 KiB of traffic per row.
__global__ void ablate_rows_kernel(float* __restrict__ base, int64_t row_ld, const float* __restrict__ b,
                                   int b_stride, int out_dim, int rank, const int32_t* __restrict__ rows,
                                   const int32_t* __restrict__ experts, int64_t n_rows, float strength) {
    const int64_t i = (int64_t) blockIdx.x;
    if (i >= n_rows || rank <= 0 || rank > kMaxRank) return;
    const int e = experts ? experts[i] : 0;
    const float* bb = b + (size_t) e * (size_t) b_stride;
    const int32_t r = rows ? rows[i] : (int32_t) i;
    if (r < 0) return;
    float* y = base + (size_t) r * (size_t) row_ld;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarp = (int) (blockDim.x >> 5);
    __shared__ float warp_sum[kMaxRank][kThreads / 32];
    __shared__ float proj[kMaxRank];

    float acc[kMaxRank];
#pragma unroll
    for (int k = 0; k < kMaxRank; ++k) acc[k] = 0.0f;
    for (int d = (int) threadIdx.x; d < out_dim; d += (int) blockDim.x) {
        const float v = y[d];
#pragma unroll
        for (int k = 0; k < kMaxRank; ++k)
            if (k < rank) acc[k] = fmaf(v, bb[(size_t) d * (size_t) rank + (size_t) k], acc[k]);
    }
#pragma unroll
    for (int k = 0; k < kMaxRank; ++k) {
        if (k >= rank) continue;
        float s = acc[k];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
        if (lane == 0) warp_sum[k][warp] = s;
    }
    __syncthreads();
    if ((int) threadIdx.x < rank) {
        float s = 0.0f;
        for (int w = 0; w < nwarp; ++w) s += warp_sum[threadIdx.x][w];
        proj[threadIdx.x] = s;
    }
    __syncthreads();

    for (int d = (int) threadIdx.x; d < out_dim; d += (int) blockDim.x) {
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxRank; ++k)
            if (k < rank) s = fmaf(proj[k], bb[(size_t) d * (size_t) rank + (size_t) k], s);
        y[d] -= strength * s;
    }
}

// "blk.<layer>.<site>.weight.lora_b" -> layer + site.  Anything else is not ours and is skipped.
bool parse_name(const std::string& name, int64_t& layer, AblateSite& site) {
    if (name.compare(0, 4, "blk.") != 0) return false;
    size_t p = 4;
    if (p >= name.size() || name[p] < '0' || name[p] > '9') return false;
    int64_t l = 0;
    while (p < name.size() && name[p] >= '0' && name[p] <= '9') {
        l = l * 10 + (name[p] - '0');
        ++p;
    }
    if (p >= name.size() || name[p] != '.') return false;
    const std::string rest = name.substr(p + 1);
    if (rest == "ssm_out.weight.lora_b") {
        site = AblateSite::kSsmOut;
    } else if (rest == "attn_output.weight.lora_b") {
        site = AblateSite::kAttnOut;
    } else if (rest == "ffn_down_shexp.weight.lora_b") {
        site = AblateSite::kShDown;
    } else if (rest == "ffn_down_exps.weight.lora_b") {
        site = AblateSite::kExperts;
    } else {
        return false;
    }
    layer = l;
    return true;
}

}  // namespace

bool abliterate_loaded() { return store().loaded; }

void abliterate_set_strength(float strength) {
    store().strength = std::isfinite(strength) ? strength : kPublishedScale;
}

float abliterate_strength() { return store().strength; }

const AblateModule* abliterate_module(int64_t layer, AblateSite site) {
    Store& st = store();
    if (!st.loaded || layer < 0 || layer >= st.n_layers) return nullptr;
    const AblateModule& m = st.mods[(size_t) layer * (size_t) AblateSite::kCount + (size_t) site];
    return m.valid() ? &m : nullptr;
}

void abliterate_free() {
    Store& st = store();
    if (st.arena) {
        cudaFree(st.arena);
        st.arena = nullptr;
    }
    st.arena_floats = 0;
    st.mods.clear();
    st.loaded = false;
    st.n_layers = 0;
    st.strength = kPublishedScale;
}

bool abliterate_load(const std::string& gguf_path, int64_t n_layers, int64_t n_embd, int64_t n_expert,
                     std::string& summary, std::string& err) {
    abliterate_free();
#if !defined(STRATA_WITH_LOOP)
    err = "abliterate: --abliterate is built for the q4_lite (Qwen4) geometry only";
    return false;
#endif
    Store& st = store();
    if (n_layers <= 0 || n_embd <= 0 || n_expert <= 0) {
        err = "abliterate: model geometry is not known yet (n_layers/n_embd/n_expert)";
        return false;
    }

    struct Item {
        int64_t layer = 0;
        AblateSite site = AblateSite::kSsmOut;
        std::string name;
        int rank = 0;
    };
    std::vector<Item> items;
    try {
        strata::GgufFile f(gguf_path);
        for (const auto& t : f.tensors()) {
            int64_t layer = 0;
            AblateSite site;
            if (!parse_name(t.name, layer, site)) continue;
            if (layer < 0 || layer >= n_layers) {
                err = "abliterate: " + t.name + " names layer " + std::to_string(layer) + " outside 0.." +
                      std::to_string(n_layers - 1);
                return false;
            }
            if (t.type != kGgufF32) {
                err = "abliterate: " + t.name + " is " + t.type_name() + ", not F32 (a LoRA GGUF's lora_b is FP32)";
                return false;
            }
            // GGUF shape order: dim 0 varies fastest.  Dense: [rank, out]; experts: [rank, out, n_expert].
            const bool ex = site == AblateSite::kExperts;
            if (t.shape.size() != (ex ? 3u : 2u)) {
                err = "abliterate: " + t.name + " has " + std::to_string(t.shape.size()) + " dims, expected " +
                      (ex ? "3" : "2");
                return false;
            }
            const int64_t rank = (int64_t) t.shape[0];
            const int64_t out = (int64_t) t.shape[1];
            if (rank < 1 || rank > kMaxRank) {
                err = "abliterate: " + t.name + " has rank " + std::to_string(rank) + " (1.." +
                      std::to_string(kMaxRank) + " supported)";
                return false;
            }
            if (out != n_embd) {
                err = "abliterate: " + t.name + " writes " + std::to_string(out) + " columns, the model's width is " +
                      std::to_string(n_embd);
                return false;
            }
            if (ex && (int64_t) t.shape[2] != n_expert) {
                err = "abliterate: " + t.name + " names " + std::to_string(t.shape[2]) + " experts, the model has " +
                      std::to_string(n_expert);
                return false;
            }
            items.push_back({layer, site, t.name, (int) rank});
        }
    } catch (const std::exception& e) {
        err = std::string("abliterate: cannot read ") + gguf_path + ": " + e.what();
        return false;
    }
    if (items.empty()) {
        err = "abliterate: " + gguf_path + " names none of ssm_out / attn_output / ffn_down_shexp / ffn_down_exps"
                                         " lora_b tensors; refusing to serve stock weights under an ablation flag";
        return false;
    }

    // One arena for everything: the dense modules (out*rank each) followed by one table per expert layer.
    size_t dense_floats = 0, expert_floats = 0;
    int n_dense = 0, n_expert_layers = 0;
    for (const auto& it : items) {
        if (it.site == AblateSite::kExperts) {
            expert_floats += (size_t) n_expert * (size_t) n_embd * (size_t) it.rank;
            ++n_expert_layers;
        } else {
            dense_floats += (size_t) n_embd * (size_t) it.rank;
            ++n_dense;
        }
    }
    const size_t total = dense_floats + expert_floats;
    std::vector<float> host(total, 0.0f);

    st.mods.assign((size_t) n_layers * (size_t) AblateSite::kCount, AblateModule{});
    // Offsets are assigned in a deterministic order (tensor order), so two loads of one file agree.
    size_t dense_at = 0, expert_at = dense_floats;
    int rank_seen = 0;
    try {
        strata::GgufFile f(gguf_path);
        for (const auto& it : items) {
            const strata::TensorInfo* t = f.find(it.name);
            if (!t) {
                err = "abliterate: " + it.name + " disappeared between reads";
                return false;
            }
            const float* src = reinterpret_cast<const float*>(f.tensor_data(*t));
            const int R = it.rank, O = (int) n_embd;
            AblateModule& m = st.mods[(size_t) it.layer * (size_t) AblateSite::kCount + (size_t) it.site];
            m.out_dim = O;
            m.rank = R;
            if (it.site == AblateSite::kExperts) {
                m.stride = O * R;
                m.b = nullptr;   // resolved to an arena pointer after the upload
                // source linear = r + R*o + R*O*e ; destination = e*O*R + o*R + r
                for (int64_t e = 0; e < n_expert; ++e)
                    for (int64_t o = 0; o < O; ++o)
                        for (int64_t r = 0; r < R; ++r)
                            host[expert_at + (size_t) e * (size_t) (O * R) + (size_t) o * (size_t) R + (size_t) r] =
                                -src[(size_t) r + (size_t) R * (size_t) o + (size_t) R * (size_t) O * (size_t) e] /
                                kPublishedScale;
                expert_at += (size_t) n_expert * (size_t) (O * R);
            } else {
                m.stride = 0;
                // source [rank, out] -> [out, rank]
                for (int64_t o = 0; o < O; ++o)
                    for (int64_t r = 0; r < R; ++r)
                        host[dense_at + (size_t) o * (size_t) R + (size_t) r] =
                            -src[(size_t) r + (size_t) R * (size_t) o] / kPublishedScale;
                dense_at += (size_t) (O * R);
            }
            rank_seen = std::max(rank_seen, R);
        }
    } catch (const std::exception& e) {
        err = std::string("abliterate: cannot read ") + gguf_path + ": " + e.what();
        return false;
    }

    void* arena = nullptr;
    if (cudaMalloc(&arena, total * sizeof(float)) != cudaSuccess) {
        err = "abliterate: no device memory for " + std::to_string(total * sizeof(float) / (1024 * 1024)) + " MB";
        cudaGetLastError();
        return false;
    }
    if (cudaMemcpy(arena, host.data(), total * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("abliterate: upload failed: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(arena);
        return false;
    }
    // Resolve the arena pointers (dense offsets and expert tables) now that the block is resident.
    {
        size_t dense_it = 0, expert_it = dense_floats;
        for (const auto& it : items) {
            AblateModule& m = st.mods[(size_t) it.layer * (size_t) AblateSite::kCount + (size_t) it.site];
            const size_t n = it.site == AblateSite::kExperts
                                 ? (size_t) n_expert * (size_t) (m.out_dim * m.rank)
                                 : (size_t) (m.out_dim * m.rank);
            if (it.site == AblateSite::kExperts) {
                m.b = static_cast<const float*>(arena) + expert_it;
                expert_it += n;
            } else {
                m.b = static_cast<const float*>(arena) + dense_it;
                dense_it += n;
            }
        }
    }
    st.arena = static_cast<float*>(arena);
    st.arena_floats = total;
    st.n_layers = n_layers;
    st.loaded = true;

    char buf[256];
    std::snprintf(buf, sizeof(buf), "%d modules, rank %d, %d expert layer(s), %.0f MB, strength %.3f", n_dense + n_expert_layers,
                  rank_seen, n_expert_layers, (double) total * sizeof(float) / (1024.0 * 1024.0), (double) st.strength);
    summary = buf;
    return true;
}

void abliterate_apply(float* base, int64_t row_ld, const AblateModule& m, const int32_t* rows, const int32_t* experts,
                      int64_t n_rows, float strength, void* stream) {
    if (!m.valid() || base == nullptr || n_rows <= 0 || row_ld <= 0) return;
    if (!std::isfinite(strength) || strength == 0.0f) return;
    if (m.rank < 1 || m.rank > kMaxRank) return;
    ablate_rows_kernel<<<(unsigned) n_rows, kThreads, 0, (cudaStream_t) stream>>>(
        base, row_ld, m.b, m.stride, m.out_dim, m.rank, rows, experts, n_rows, strength);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) ck(e, "launch");
}

void abliterate_rows(float* base, int64_t row_ld, const AblateModule& m, const int32_t* rows, const int32_t* experts,
                     int64_t n_rows, float strength, void* stream) {
    if (!store().loaded) return;
    abliterate_apply(base, row_ld, m, rows, experts, n_rows, strength, stream);
}

}  // namespace strata::kernels
