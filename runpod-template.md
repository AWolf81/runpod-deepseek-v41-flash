# DeepSeek-V4.1-Flash (llama.cpp) — experimental

Serves DeepSeek-V4.1-Flash (Unsloth GGUF, UD-Q2_K_XL) with llama.cpp's `llama-server`
on port 8000, OpenAI-compatible API. **Experimental.** Tested 2026-12-13: 25-30 tok/s on 1 GPU, 55-59 tok/s on 2 GPUs, up to 85 tok/s with DSpark, see the repo for benchmarks.

Full docs: https://github.com/AWolf81/runpod-deepseek-v41-flash

## Before deploying
- GPU: RTX PRO 6000 (96 GB), CUDA 12.8+ driver
- Volume disk: 400 GB at `/workspace` (not a network volume)
- Set `LLAMA_API_KEY` (required) and optionally `HF_TOKEN`

## First boot
Downloads ~335 GB to `/workspace/models` (the log shows time, speed and GPU cost).
Later boots of the same pod reuse it. Terminating deletes it.

## Use
    curl https://<pod-id>-8000.proxy.runpod.net/v1/chat/completions \
      -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"deepseek-v4.1-flash","stream":true,"messages":[{"role":"user","content":"Hi"}]}'

Use streaming: the RunPod proxy cuts requests that take longer than 100 s.

## Tuning
`LLAMA_N_CPU_MOE` (default 28) is how many expert layers stay in system RAM.
Lower = faster, but needs more VRAM. 24 tested best on a 96 GB card (25-30 tok/s).
2 GPUs: `LLAMA_N_CPU_MOE=4` and `LLAMA_EXTRA_ARGS=--tensor-split 55,45` (55-59 tok/s).
2 GPUs + speculative decoding (recommended): add `DS_DRAFT=Q8_0` and use `LLAMA_N_CPU_MOE=6` (66-85 tok/s).
Closest to the original weights: 3 GPUs, 500 GB volume, `DS_QUANT=UD-Q4_K_XL`, `DS_ENGRAM=Q6_K`,
`DS_DRAFT=Q8_0`, `LLAMA_N_CPU_MOE=5`, `LLAMA_EXTRA_ARGS=--tensor-split 40,30,30` (68-87 tok/s).
