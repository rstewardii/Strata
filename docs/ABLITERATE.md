# Runtime abliteration adapter (experimental, off by default)

`--abliterate FILE` applies a **rank-2 refusal-subspace projection** to a model's residual writers while it is served. It is
opt-in: no flag means no projection, and the engine's default path is unchanged.

The adapter is a small LoRA-style GGUF. Only its `lora_b` tensors are read; `lora_a` is deliberately ignored. For a projection
whose output is `y = W x`, the published edit

```
W' = W - 1.5 B B^T W
```

has the same result when it is applied to the output:

```
y' = y - strength * B (B^T y)
```

No weight is rewritten, so the adapter is independent of the quant and of any later requantization, and `--abliterate-strength 0`
restores the stock model exactly.

## Supported builds

The projection is implemented in the **q4_lite (Qwen4-35B-A3B) geometry** on **CUDA and HIP**. The q4_lite build is also the one
the Qwen4 family serves. Other geometries refuse the flag at load rather than serving stock weights under an ablation flag.
Metal and SYCL builds carry a stub that refuses it for the same reason.

## Turning it on

```sh
strata --serve ... --abliterate /path/to/adapter.gguf --abliterate-strength 1.5
```

`1.5` is the adapter's published value and is the default. `0` is a no-op. A launcher can use the environment instead:

```sh
STRATA_ABLITERATE=/path/to/adapter.gguf
STRATA_ABLITERATE_STRENGTH=1.5
```

The command-line value wins over the environment.

## Adapter format

A GGUF with FP32 tensors named for the sites the edit changes:

| Tensor | Shape (GGUF order) | Site |
| --- | --- | --- |
| `blk.N.ssm_out.weight.lora_b` | `[rank, 2048]` | Gated DeltaNet output projection |
| `blk.N.attn_output.weight.lora_b` | `[rank, 2048]` | Sparse-attention output projection |
| `blk.N.ffn_down_shexp.weight.lora_b` | `[rank, 2048]` | Shared-expert down projection |
| `blk.N.ffn_down_exps.weight.lora_b` | `[rank, 2048, n_expert]` | Routed-expert down projection |

`N` is the layer. Rank 1 to 8 is supported; the published Qwen4 adapter uses rank 2. The loader refuses a non-F32 tensor, a
wrong output width or expert count, a rank outside 1..8, and a file that names none of the four sites.

A module the adapter does not name is left exactly as it is. The MTP head, PLE table and vision tower are not edited.

## Limits

- The prompt path refuses a peer-split expert layout or an FP16 expert buffer rather than projecting only part of the rows.
  The decode path applies to its packed local rows; it has not been validated on a peer-split or FP16-expert configuration.
- The adapter is a runtime edit, not a different model file. It does not repair a bad quant and does not replace the model's
  own licence or safety policy.
- It is experimental: measure the effect on your own prompts and keep the strength at or below the value the adapter was
  published with.

## Safety and provenance

Applying this adapter removes a safety behaviour. You are responsible for what the model writes with it on, and for complying
with the model's and adapter's licences. The adapter used to develop the feature is a rank-2 LoRA recovered from an
abliterated Qwen4-35B-A3B build; read that adapter's own model card for its licence and attribution. If it is a derivative of
[`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), the Qwen terms apply as well. The adapter file is **not**
shipped with Strata. Supply your own file and its licence notice.

## Verification

`engine/tests/kernels/abliterate_test.cu` checks the projection against a CPU reference (dense and expert rows), checks that
strength 0 is an exact no-op, and runs the loader's refusals on synthetic GGUFs. It is built and run by the CUDA q4_lite test
configuration:

```sh
ctest --test-dir <build> -R abliterate_test
```
