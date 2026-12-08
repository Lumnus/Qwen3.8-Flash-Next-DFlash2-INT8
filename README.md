---
base_model: incoai/Qwen3.8-Flash-Next-DFlash2
base_model_relation: quantized
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- speculative-decoding
- dflash2
- draft-model
- block-diffusion
- compressed-tensors
- w8a8
- int8
- qwen
- vllm
- intel-xpu
- intel-arc
---

# Qwen3.8-Flash-Next-DFlash2-INT8: DFlash2 draft model for Qwen3.8-Flash-Next, W8A8 (INT8)

> [!Important]
> This is a draft model for speculative decoding. It is not a language model on its own: it proposes tokens, and the target model verifies every one. Produced for and tested with the kit [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) (`main`), on Intel Arc Pro B70 cards. It is a generic compressed-tensors INT8 (W8A8) checkpoint: any INT8-capable engine with DFlash2 support can run it, or be adapted to run it.

This is the DFlash 2 draft model that Inco AI published for Qwen3.8-Flash-Next ([incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2), revision `a22a1744`), with its linear layers quantized to INT8 weights and INT8 activations. We did not train it and did not change its architecture or its non-linear tensors.

## What it drafts for

Target: [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and its quantizations. We serve it with [Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound) (our INT8-execution checkpoint). The draft reads hidden states from five target layers (5, 15, 25, 35, 45 of 48), so it needs the same target family; it shares the target's embedding and output head and ships neither.

## What was changed

Data-free round-to-nearest quantization, no calibration data:

1. 46 linear layers (the `fc` input projection, the q, k, v, o, gate, up and down projections of the 5 layers, and the 10 convolution kernel projections) are INT8 with one symmetric scale per output channel; activations are quantized to INT8 per token at run time (`compressed-tensors`, format `int-quantized`).
2. 35 tensors stay BF16 and byte-identical to the source: the candidate selector's hidden projection and both codebooks, the norms, the convolution base kernels.
3. Tool: llm-compressor 0.15.0 with compressed-tensors 0.20.1. Weight error per module 0.89 to 1.35 % relative L2 (the `fc` layer 2.2 %), mean 1.09 %.
4. Size: `model.safetensors` 1,206,140,008 B to 731,293,256 B (-474,846,752 B, -39.4 %). The two codebooks are a large part of the file and stay BF16.

Files: `config.json` is the source's plus a `quantization_config` block; `model.safetensors` sha256 `6c3a1c2356bb350e6abbb402d0aaa9bf0e59ac4e7d858384acde74fb6a1df5df`; `config.json` sha256 `ac1d0142012bdf1c9b703479b81ac929914b43510f7bca4ad0e5ccf55ac71461`.

## Engine

The measured rows were taken with the kit [github.com/Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) (`main`) and its engine ([github.com/Lumnus/vllm](https://github.com/Lumnus/vllm), [github.com/Lumnus/vllm-xpu-kernels](https://github.com/Lumnus/vllm-xpu-kernels)) on Intel Arc Pro B70 cards. The checkpoint is a generic compressed-tensors INT8 (W8A8) checkpoint; any INT8-capable engine with DFlash2 support can run it, or be adapted to run it. Upstream's own serving recipe (SGLang, BF16 draft) is on the source card.

Speculative config of our INT8 presets (7 draft tokens; draft tensor parallel equals the card count, 4 on four cards and 2 on two):

```
--speculative-config '{"method":"dflash","model":"<this repo, local path>","num_speculative_tokens":7,"draft_tensor_parallel_size":<cards>,"draft_sample_method":"probabilistic","rejection_sample_method":"standard","attention_backend":"TRITON_ATTN"}'
```

The kit's INT8 presets (`qfn4-l35d8d-8`, `qfn2-l35d8d-8`, `qfn1-l35d8d-8` and the sparse-attention `qfn4-l35s8d-8`, `qfn2-l35s8d-8`) use this drafter; its BF16 presets (`qfn4-l35d16d-8`, `qfn4-l35s16d-8`, on Intel's W4A16 weights) use the source BF16 drafter.

## Measured results

Intel Arc Pro B70, four cards, our `l35` engine, the W4A8 checkpoint above, drafter as in this repository, 7 draft tokens, 512 generated tokens, thinking off.

| shape | decode, 1 stream | tokens accepted per draft step (of 7) | mean tokens per step |
|---|---|---|---|
| code, temperature 0 | 294.1 tok/s | 4.47 (range 4.21 to 4.82, 6 runs) | 5.47 |
| code after a 21K-token context | 231.6 tok/s | 4.38 and 4.68 (2 runs) | 5.38 and 5.68 |
| prose, temperature 0.7 | 126.6 tok/s | 1.34 (range 1.24 to 1.41, 6 runs) | 2.34 |

Acceptance follows the text: long, regular output such as code accepts most of the draft; free prose accepts about one token. The decode rates and the accepted counts come from different runs of the same checkpoint and engine line (the counts from an earlier tree), so read them as a pair, not as a ratio.

Not measured, stated plainly:

1. Decode speed with this drafter against no drafter on the same checkpoint and engine: no such row exists.
2. This drafter against the BF16 source drafter on the same target: no paired run exists. The only quantization-fidelity checks are module-level (the weight errors above); an acceptance comparison of the same INT8 recipe was made on a different drafter (Qwen3.8-27B) and is not carried over.
3. Long-context acceptance beyond about 74K tokens and any agentic workload.

For reference, the source card reports its own results on an NVIDIA GB300 under SGLang with the FP8 target (acceptance length 2.83 to 3.26 over five tasks, 3 draft tokens per step, one stream): those numbers belong to that setup and are not ours.

## Limitations

1. Limited testing, as above.
2. All rows were measured with the kit's engine on Intel Arc Pro B70 cards.
3. The two codebooks and the selector projection stay BF16, so the memory saved is smaller than the file-size drop suggests.

## License and attribution

The source model, Qwen3.8-Flash-Next-DFlash2 by Inco AI, declares the Apache License 2.0 in its model card metadata. This repository is a derivative (quantized) work and keeps that license: `LICENSE` is the standard Apache License 2.0 text (the source repository ships no license file and names no copyright holder in one, so there is no source notice to carry over), and no other license applies here.

Changes, as the license asks us to state them: we quantized the 46 linear layers of `model.safetensors` to INT8 (round-to-nearest, no training) and added a `quantization_config` block to `config.json`, as described under "What was changed". Nothing else differs from the source: the architecture, the config values and the 35 BF16 tensors are unchanged.

The model and method are the work of Inco AI and of the DFlash authors. If you use this draft model, please cite:

1. Inco AI, "DFlash 2: Keep Drafting Parallel", 2026.
2. Chen, Liang and Liu, "DFlash: Block Diffusion for Flash Speculative Decoding", ICML 2026.

(Citation wording as given on the source card.) The target model is the work of the Qwen team under its own license; see its card.

## Not affiliated

Lumnus is independent. We are not affiliated with or endorsed by Inco AI, the Qwen team, Intel or the vLLM project; their names here describe what this work builds from and runs on.
