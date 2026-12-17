# DeepSeek-V4.1-Flash-1214 (llama.cpp), v0.2.0, experimental

## Settings: pick the number of GPUs first

| | **2× RTX PRO 6000 (recommended, template default)** | 1× RTX PRO 6000 |
|---|---|---|
| GPU count when deploying | **2** | 1 |
| `DS_DRAFT` | `Q8_0` | remove it |
| `LLAMA_N_CPU_MOE` | `6` | `24` |
| `LLAMA_EXTRA_ARGS` | `--tensor-split 55,45` | remove it |
| `LLAMA_CTX_SIZE` | `262144` (256K, tested) | `131072` (128K, tested) |
| `GPU_PRICE_PER_HR` (download cost in the log) | `5.44` | `2.75` |
| Decode speed | 65-80 tok/s (1214) | 25-30 tok/s (1017) |
| Cost (Secure Cloud) | about $5.44/hr | about $2.75/hr |

The template is set for **2 GPUs**. Deploying it unchanged on 1 GPU runs out of memory while
loading: change the variables in the right column under "Edit Template" before deploying.

Both: RTX PRO 6000 (96 GB), CUDA 12.8+ driver, **400 GB Volume disk** at `/workspace` (not a
network volume), and a RunPod secret `LLAMA_API_KEY` (required, protects your endpoint).
`HF_TOKEN` is optional and not set (the model repo is public); add it if you have one.

RAM is assigned per GPU and the deploy page cannot filter on it. To get enough, deploy with the
REST API and `minRAMPerGPU` (2 GPUs: 100, 1 GPU: 150), see "Create a pod" in the repo README.

---

Serves DeepSeek-V4.1-Flash-1214 (Unsloth GGUF, UD-Q2_K_XL) with llama.cpp's `llama-server` on
port 8000, OpenAI-compatible API, including tool calls (parallel calls tested). **Experimental.**
1214 tested 2026-12-17 on 2 GPUs; 1017 tested 2026-12-13. For the older 1017 release, add
`DS_REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF` (on a new volume).
Full docs and benchmarks: https://github.com/AWolf81/runpod-deepseek-v41-flash

## First boot
Downloads ~343 GB (model + drafter; 335 GB without drafter) to `/workspace/models`; the log shows
time, speed and GPU cost. Download speed varies by host (240-3,136 MB/s seen). Later boots of the
same pod reuse it. Terminating deletes it.

## Use
    curl https://<pod-id>-8000.proxy.runpod.net/v1/chat/completions \
      -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
      -d '{"model":"deepseek-v4.1-flash","stream":true,"messages":[{"role":"user","content":"Hi"}]}'

Use streaming: the RunPod proxy cuts requests that take longer than 100 s.
Web UI: `https://<pod-id>-8000.proxy.runpod.net/` (asks for the API key).
Thinking: `"chat_template_kwargs": {"thinking_mode": "chat"}` (off, fastest) or
`{"thinking_mode": "thinking", "reasoning_effort": 100}` (best quality, much slower).

## Other setups
- 2 GPUs without drafter: remove `DS_DRAFT`, `LLAMA_N_CPU_MOE=4` (55-59 tok/s).
- Closest to the original weights: 3 GPUs, 500 GB volume, `DS_QUANT=UD-Q4_K_XL`, `DS_ENGRAM=Q6_K`,
  `DS_DRAFT=Q8_0`, `LLAMA_N_CPU_MOE=5`, `LLAMA_EXTRA_ARGS=--tensor-split 40,30,30` (68-87 tok/s).

`LLAMA_N_CPU_MOE` is how many expert layers stay in system RAM: lower is faster but needs more VRAM.
Set options with the variables above and `LLAMA_EXTRA_ARGS`; `LLAMA_ARG_*` variables are
overridden by the flags the start script passes.
