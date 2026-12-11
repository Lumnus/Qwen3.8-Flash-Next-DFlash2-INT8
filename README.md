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

# Qwen3.8-Flash-Next-DFlash2-INT8

INT8 (W8A8) DFlash2 draft model for [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and its quantizations, in compressed-tensors format. It is a data-free round-to-nearest quantization of Inco AI's [Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2); the architecture and the BF16 codebooks are unchanged. It is a draft model only: the target verifies every token.

The INT8 drafter gives small, acceptable improvements over the BF16 one: it is 39 % smaller (731 MB against 1.21 GB), which leaves more KV cache room. On the sibling Qwen4 drafter the paired run shows acceptance level with BF16, code decode +3.8 % and KV +1.0 %; no paired run exists for this one.

## Where it runs

Universal, not tied to any one engine or GPU: any INT8-capable GPU (Intel, AMD, NVIDIA Ampere and newer) with any engine that supports DFlash2 and captures the target's hidden states the SGLang way (kept in `config.json`). Pairs with [Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound) or any other quantization of the base. On Intel Arc Pro B70 the kit [Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) uses it in its `qfn*-l35d8d-8` presets.

## Quick start

Generic path, 7 draft tokens, draft tensor parallel equal to the target's:

```bash
vllm serve <target> --speculative-config '{"method":"dflash","model":"Lumnus/Qwen3.8-Flash-Next-DFlash2-INT8","num_speculative_tokens":7,"draft_tensor_parallel_size":<cards>}'
```

## Results

4 x Arc Pro B70, kit engine `l35`, target [Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound](https://huggingface.co/Lumnus/Qwen3.8-Flash-Next-W4A8-AutoRound), thinking off.

| shape | decode, 1 stream | tokens accepted per step (of 7) |
|---|---|---|
| code | 294.1 tok/s | 4.47 |
| prose | 126.6 tok/s | 1.34 |

Acceptance follows the text: code accepts most of the draft, free prose about one token.

## License and attribution

Apache License 2.0, as the source; quantized by round-to-nearest with llm-compressor, nothing else changed. The model and method are the work of Inco AI and the DFlash authors; please cite Inco AI, "DFlash 2: Keep Drafting Parallel" (2026), and Chen, Liang and Liu, "DFlash: Block Diffusion for Flash Speculative Decoding" (ICML 2026). Lumnus is not affiliated with Inco AI, Qwen, Intel or the vLLM project.

Tag `v1`.
