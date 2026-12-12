// include/strata/kernels/abliterate.hpp - runtime refusal-subspace ablation on the residual writers.
//
// Opt-in (--abliterate <adapter.gguf> [--abliterate-strength S]): the adapter stores a rank-2 refusal subspace
// `B` per module (llama.cpp's `*.lora_b`, the exact low-rank form of `W' = W - 1.5 * B * B^T * W`).  Because
//     W' x = W x - 1.5 * B * (B^T * (W x)),
// the edit can be applied to a projection's OUTPUT, with no access to W, no requantization and no dependence on
// the quant the base weights were stored in.  The published adapter's `lora_a` (B^T W) is therefore unused here:
// only the direction (lora_b) travels, which is quant- and fine-tune-independent.
//
// The adapter file carries, for layers 8..33 of Qwen4-35B-A3B: ssm_out (GDN o_proj, 20 layers), attn_output
// (sparse attention o_proj, 6 layers), ffn_down_shexp (shared expert down, 26) and ffn_down_exps (the fused
// routed experts, 3-D, 26) - 78 modules and 156 F32 tensors in total.  A module the adapter does not name is left
// exactly as it is (the edit is selective, as published: body layers only).
#pragma once

#include <cstdint>
#include <string>

namespace strata::kernels {

/// The residual-writer sites the adapter edits.  The order is the adapter's own (and is part of the store's
/// indexing, so it must not be reordered).
enum class AblateSite : int {
    kSsmOut = 0,   ///< `ssm_out.weight` (Gated DeltaNet output projection)
    kAttnOut = 1,  ///< `attn_output.weight` (sparse-attention o_proj)
    kShDown = 2,   ///< `ffn_down_shexp.weight` (shared expert down)
    kExperts = 3,  ///< `ffn_down_exps.weight` (routed experts, 3-D [in, out, n_expert])
    kCount = 4,
};

/// One loaded module.  `b` is the device copy in the kernel's layout:
///   * dense sites: [out_dim, rank] FP32 row-major;
///   * kExperts:    [n_expert, out_dim, rank] FP32, one contiguous out_dim*rank block per expert (`stride`).
struct AblateModule {
    const float* b = nullptr;
    int out_dim = 0;
    int rank = 0;
    int stride = 0;   ///< floats per expert for kExperts; 0 for a dense module
    bool valid() const { return b != nullptr && out_dim > 0 && rank > 0; }
};

/// Load the adapter GGUF and upload its `B` directions to the current CUDA device.  `summary` receives a
/// one-line account of what was loaded (for the engine's stderr line), `err` a precise reason on refusal.
/// Refuses: a non-F32/mis-shaped tensor, a rank outside 1..8, an output width other than `n_embd`, an expert
/// count other than `n_expert`, and a file that names none of the four sites (silently doing nothing is the
/// failure mode this refuses: a user who asked for ablation must not be served stock weights instead).
bool abliterate_load(const std::string& gguf_path, int64_t n_layers, int64_t n_embd, int64_t n_expert,
                     std::string& summary, std::string& err);

/// Free the device arena (safe when unloaded).
void abliterate_free();

bool abliterate_loaded();

/// The multiplier on the published edit: `y -= strength * B (B^T y)`.  1.5 is the adapter's own value
/// (`lora_b = -1.5 * B`); 0 is an exact no-op (the stock model, bit for bit).
void abliterate_set_strength(float strength);
float abliterate_strength();

/// The module for (layer, site), or nullptr when the adapter does not edit it.
const AblateModule* abliterate_module(int64_t layer, AblateSite site);

/// The raw projection: `base[rows[i]] -= strength * B_e (B_e^T base[rows[i]])` for every i, where `e = experts[i]`
/// indexes the kExperts table (ignored for a dense module).  `rows == nullptr` means row i is row i (the packed
/// `[n_tok, top_k]` decode buffer); otherwise `rows` is the row permutation (`slot`) the prompt path keeps.
/// `row_ld` is the row stride in floats.  No store check, so the parity test can compare the kernel to a CPU
/// reference without loading an adapter; `abliterate_rows` is the entry point the engine calls.
void abliterate_apply(float* base, int64_t row_ld, const AblateModule& m, const int32_t* rows, const int32_t* experts,
                      int64_t n_rows, float strength, void* stream);

/// The checked entry point: a no-op when unloaded, strength is 0, or the module is not loaded; otherwise calls
/// `abliterate_apply`.
void abliterate_rows(float* base, int64_t row_ld, const AblateModule& m, const int32_t* rows, const int32_t* experts,
                     int64_t n_rows, float strength, void* stream);

}  // namespace strata::kernels
