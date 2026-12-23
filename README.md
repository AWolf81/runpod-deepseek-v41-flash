# DeepSeek-V4.1-Flash on a RunPod Pod (llama.cpp)

[![Release](https://img.shields.io/github/v/release/AWolf81/runpod-deepseek-v41-flash?include_prereleases)](https://github.com/AWolf81/runpod-deepseek-v41-flash/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Status: experimental](https://img.shields.io/badge/status-experimental-orange)](#results)
[![llama.cpp b13186](https://img.shields.io/badge/llama.cpp-b13186-informational)](https://github.com/ggml-org/llama.cpp/releases/tag/b13186)
[![RunPod template](https://img.shields.io/badge/RunPod-template-673ab7)](https://console.runpod.io/hub/template/yyvado2r7r?ref=nqca85x5)

Run the 748B-parameter DeepSeek-V4.1-Flash on rented RTX PRO 6000 cards and use it through an
OpenAI-compatible API. There is no Docker image to build: the RunPod template uses the official
llama.cpp image and runs [start.sh](start.sh) from this repo. You set the options as environment
variables when you create the pod.

**Model release: DeepSeek-V4.1-Flash-1214** (since v0.2.0, with parallel tool calls), see
[1214 results](#deepseek-v41-flash-1214-default-since-v020). 1017 is still available with `DS_REPO`.

**Agents (since v0.3.0):** set `DSH_VERSION=0.3.0-rc.4` and the pod also runs
[DeepSeek Harness](#deepseek-harness-on-the-pod), DeepSeek's agent, next to the model; or connect
[opencode](#opencode-on-your-computer) on your computer to the pod's API.

**Use the public template:** [DeepSeek-V4.1-Flash on RunPod](https://console.runpod.io/hub/template/yyvado2r7r?ref=nqca85x5). It is set up for 2 GPUs;
for 1 GPU see the settings table in the template README.

**Recommended: 2× RTX PRO 6000 with DSpark speculative decoding** (`DS_DRAFT=Q8_0`,
`LLAMA_N_CPU_MOE=6`, `LLAMA_LOAD_MODE=none`, `LLAMA_EXTRA_ARGS=--tensor-split 55,45 -b 2048 -ub 1024`).
It decodes at 66-86 tok/s and reads prompts at ~1,500 tok/s ([Prompt processing](#prompt-processing-prefill-since-v021)) for
about $5.44/hr, the lowest cost per token of all setups we measured, and faster than a 4-GPU pod
with the whole model in VRAM. One GPU works too (25-30 tok/s, experts in system RAM). See
[Results](#results) and [Cost per result](#cost-per-result).

[![Two pelicans riding bicycles: 2× RTX PRO 6000 with thinking off (85 tok/s, $0.10) and 3× RTX PRO 6000 with thinking effort 100 (54 tok/s, $2.42). ](docs/pelicans-runpod.gif)](docs/pelicans-runpod.mp4)

Same prompt as Axel Labs. Full-resolution video: [MP4](docs/pelicans-runpod.mp4) (1920×1080, 8 s).

> [!WARNING]
> **Experimental.** 1214 tested on 2026-12-17 on one 2-GPU pod with the template defaults
> (80 tok/s, tool calls 10/10), prompt processing tuned on 2026-12-19 (2.4× faster). 1017 tested on 2026-12-13 on seven pods: UD-Q2_K_XL on 1× RTX PRO 6000
> (25-30 tok/s) and 2× (55-59 tok/s, 66-86 tok/s with DSpark), UD-Q4_K_XL on 3× with DSpark
> (68-87 tok/s) and UD-Q8_K_XL on 4× with everything in VRAM (48 tok/s), see [Results](#results).
> Other quants are untested, and each setting ran on one pod. Please open an issue with your results.

The model is split three ways:

| Part ([UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)) | Size | Where it lives |
|---|---|---|
| Attention, shared experts, output | ~10 GB | GPU |
| Routed experts, 40 layers | ~190 GB | split between GPU and system RAM by `LLAMA_N_CPU_MOE` |
| Engram table (`per_layer_token_embd.weight`) | 135 GB | local disk, rows read on demand |

## Inspiration

Axel Labs showed
[DeepSeek-V4.1-Flash on one RTX 4090](https://axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090)
with most of the weights in system RAM. This repo tries the same idea on a rented pod with open
tools. It is not a reproduction, so don't expect the same numbers:

| | Axel Labs | This repo |
|---|---|---|
| Engine | their own "Axel Engine", not published | llama.cpp |
| Weights | original, not re-quantized (510 GB) | 2-bit dynamic quant (335 GB), lower quality |
| GPU | RTX 4090, 24 GB | RTX Pro 6000, 96 GB |
| System RAM | 468 GiB used | ~188 GB available |
| CPU | full EPYC 9534 socket | 32 vCPUs of an EPYC 9554 |
| Decode | 79 tok/s in one showcase run, 43 tok/s over 18 short prompts | 25-30 tok/s on 1 GPU, 55-59 tok/s on 2 GPUs, 66-85 tok/s on 2 GPUs with DSpark, see [Results](#results) |

## Results

### DeepSeek-V4.1-Flash-1214 (default since v0.2.0)

DeepSeek released [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) on
2026-12-14. DeepSeek reports large gains on agent and coding tasks (Terminal-Bench 4.1: 61.1 vs
39.2 for 1017) and **parallel tool calls** (several tool calls in one reply). Unsloth's
[1214 GGUFs](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) have the same layout and
sizes as 1017 (UD-Q2_K_XL: 335 GB, DSpark drafter included), so `start.sh` needed only the new
default `DS_REPO`. For 1017, set `DS_REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF`.

Tested 2026-12-17 on the template defaults (2× RTX PRO 6000, 377 GB RAM, 64 vCPUs, $5.38/hr,
`DS_DRAFT=Q8_0`, `LLAMA_N_CPU_MOE=6`, `--tensor-split 55,45`, `LLAMA_CTX_SIZE=262144`,
llama.cpp b13186). Download: 342.8 GB in 204 s.

| Test | 1214 | 1017, same settings |
|---|---|---|
| Pelican, thinking off, 4 runs | 80.4 tok/s, 77 s, 6,089 tokens, 4/4 complete, 78% drafts accepted | 86.0 tok/s, 78 s, 6,564 tokens, 4/4, 87% accepted |
| 18 short prompts × 256 tokens | 65.4 tok/s, 54% accepted | 65.6 tok/s, 51% accepted |
| Needle, 60,677 tokens | 3/3, prompt 619 tok/s, TTFT 99 s, decode 67.6 tok/s | 3/3, prompt 567-606 tok/s at 256K context ([Long context](#long-context-256k-on-2-gpus)) |
| Tool calls (`tools` test) | **10/10**, thinking off and on | not tested |

- **Speed and cost are the same as 1017.** The drafter is accepted less often on the pelican (78%
  instead of 87%), so it decodes about 7% slower, but 1214 writes shorter SVGs: about 77 s and
  $0.12 per pelican either way.
- **Tool calls work with llama.cpp b13186**, including parallel calls:
  one call; two calls of the same tool (weather in Berlin and Paris); two different tools at once
  (weather and time); a round trip where the tool results go back and the answer uses them; and a
  question that needs no tool. Each case with thinking off and on
  (`scripts/axel_suite.py --label <label> tools`, raw replies in `tools.json`).
- **Pelicans:** runs 1, 3 and 4 are good, run 4 one of the cleanest so far. In run 2 the bike falls
  apart: the wheels roll away while the pelican pedals in the air.

<table>
<tr><td align="center"><b>Run 1</b><br><img src="docs/pelican-1214-UD-Q2_K_XL-2gpu-dspark-rep1.svg" width="190" alt="Pelican, DeepSeek-V4.1-Flash-1214, 2 GPUs with DSpark, thinking off, run 1"></td><td align="center"><b>Run 2</b><br><img src="docs/pelican-1214-UD-Q2_K_XL-2gpu-dspark-rep2.svg" width="190" alt="Pelican, DeepSeek-V4.1-Flash-1214, 2 GPUs with DSpark, thinking off, run 2"></td><td align="center"><b>Run 3</b><br><img src="docs/pelican-1214-UD-Q2_K_XL-2gpu-dspark-rep3.svg" width="190" alt="Pelican, DeepSeek-V4.1-Flash-1214, 2 GPUs with DSpark, thinking off, run 3"></td><td align="center"><b>Run 4</b><br><img src="docs/pelican-1214-UD-Q2_K_XL-2gpu-dspark-rep4.svg" width="190" alt="Pelican, DeepSeek-V4.1-Flash-1214, 2 GPUs with DSpark, thinking off, run 4"></td></tr>
</table>

**Thinking effort 100, one run** (`--effort 100 pelican`): 68,205 tokens in 1,232 s (20.5 min) at
55.4 tok/s, 42% drafts accepted, about $1.86. Two jointed legs follow the pedals and the card is
strapped to the back; close to the best 1017 run (effort 100, run 2: 58,213 tokens, 1,070 s on
3 GPUs). Thinking stays expensive: use it only when quality matters more than time.

<table>
<tr><td align="center"><b>1214, effort 100, 2 GPUs</b><br><img src="docs/pelican-1214-UD-Q2_K_XL-think100.svg" width="390" alt="Pelican, DeepSeek-V4.1-Flash-1214, thinking effort 100"></td><td align="center"><b>1017, effort 100, run 2, 3 GPUs</b><br><img src="docs/pelican-UD-Q4_K_XL-think100-2.svg" width="390" alt="Pelican, DeepSeek-V4.1-Flash-1017, thinking effort 100, run 2"></td></tr>
</table>

Raw data: [results/1214-UD-Q2_K_XL-2gpu-ncmoe6-dspark-think100](results/1214-UD-Q2_K_XL-2gpu-ncmoe6-dspark-think100).

Raw data: [results/1214-UD-Q2_K_XL-2gpu-ncmoe6-dspark](results/1214-UD-Q2_K_XL-2gpu-ncmoe6-dspark).

### Prompt processing (prefill, since v0.2.1)

Tested 2026-12-19 on one 2× RTX PRO 6000 pod (377 GB RAM, 64 vCPUs, $5.38/hr), 1214, 256K
context, DSpark on, llama.cpp b13186. `prefill` test of `scripts/axel_suite.py`: a new log for
each size, prompt cache off. Decode: 2 pelicans and the 18 short prompts. Raw data in
[results/prefill-tuning](results/prefill-tuning).

| Setting | Prompt 8K | Prompt 32K | Prompt 64K | Pelican decode | Short prompts |
|---|---|---|---|---|---|
| v0.2.0 template: `-ub 512`, mmap, `LLAMA_N_CPU_MOE=6` | 582 tok/s | 629 | 627 (106 s) | 80-86 tok/s | 64-65 tok/s |
| Pinned RAM (`LLAMA_LOAD_MODE=none`) | 917 | 1,007 | 1,009 | 85.8 | 64.5 |
| **Pinned + `-b 2048 -ub 1024`, N=6 (v0.2.1 template)** | **1,274** | **1,545** | **1,531 (43 s)** | **84.5** | **63.9** |
| Pinned + `-ub 2048`, N=8, `--tensor-split 58,42` | 1,125 | 1,903 | 1,823 | 70.6 | 59.1 |
| Pinned + `-b 4096 -ub 4096`, N=11, `--tensor-split 60,40` | 948 | 2,155 | 2,247 (30 s) | 63.7 | 51.4 |
| Pinned + `-b 8192 -ub 8192`, N=17, `--tensor-split 67,33` | 663 | 2,271 | 2,147 | | |
| mmap + `-ub 2048`, N=8, `--tensor-split 58,42` | 880 | 1,205 | 1,213 | | |
| mmap + `-b 4096 -ub 4096`, N=11, `--tensor-split 60,40` | 816 | 1,608 | 1,574 | | |

- **Why it was slow:** for a prompt, llama.cpp copies the experts that stay in system RAM to the
  GPU once per ubatch, by default every 512 tokens. With mmap they come from pageable memory.
- **Pinned RAM** (`LLAMA_LOAD_MODE=none`) copies them at full PCIe speed: 1.6× on its own, with
  no cost to decode. The pod then needs the RAM experts (~30 GB at N=6) as pinned memory.
- **A larger ubatch** copies them less often, but the compute buffers grow with it and push more
  expert layers into RAM (higher `LLAMA_N_CPU_MOE`), which slows decode. `-ub 1024` is the largest
  that still fits with N=6. `-ub 4096` reads prompts 3.6× faster but decodes 26% slower; it suits
  agents with long prompts and short answers. `-ub 8192` gains nothing more: it needs N=17, and
  llama.cpp turns off pipeline parallelism to fit.
- `-ub 2048` with N=6 or 7 and `-ub 4096` with N=6 or 10 run out of memory while loading.
- For comparison: SGLang on 8× RTX PRO 6000 (original weights, TP8) reports ~7,000 tok/s, limited
  by PCIe ([sglang#40877](https://github.com/sgl-project/sglang/issues/40877)). For repeated
  prompts (agents, chats), llama-server's prompt cache skips the part that is already processed.

### DeepSeek-V4.1-Flash-1017

Everything below this point was measured with 1017 (v0.1.x).

Tested 2026-12-13 with image `server-cuda-b13186`, Secure Cloud, on seven pods (UD-Q2_K_XL unless
noted):

- **1× RTX PRO 6000** Blackwell Server Edition, 188 GB RAM, 32 vCPUs (EPYC 9554), $2.69/hr:
  `LLAMA_N_CPU_MOE=28` and `24` at 64K context, then `24` at 128K.
- **2× RTX PRO 6000**, 377 GB RAM, 32 vCPUs, $5.38/hr: `LLAMA_N_CPU_MOE=4`,
  `LLAMA_EXTRA_ARGS=--tensor-split 55,45`, 64K context.
- **2× RTX PRO 6000 + DSpark**, same pod type: `LLAMA_N_CPU_MOE=6`, the same tensor split,
  `DS_DRAFT=Q8_0` ([speculative decoding](#speculative-decoding-dspark), 3 tokens per step).
  A second pod (566 GB RAM) with the same settings ran four more pelicans with thinking off (shown under [Thinking on](#thinking-on)).
- **3× RTX PRO 6000 + DSpark, UD-Q4_K_XL** (original MXFP4 experts, Q6_K Engram table), 565 GB RAM,
  48 vCPUs, $8.07/hr: `DS_QUANT=UD-Q4_K_XL`, `DS_ENGRAM=Q6_K`, `DS_DRAFT=Q8_0`,
  `LLAMA_N_CPU_MOE=5`, `--tensor-split 40,30,30`. See [Closest to Axel Labs](#closest-to-axel-labs-ud-q4_k_xl-on-3-gpus).
  A second pod with the same settings ran the [pelican with thinking on](#thinking-on).
- **4× RTX PRO 6000, UD-Q8_K_XL, everything in VRAM** (reference run, no drafter), 754 GB RAM,
  128 vCPUs, $10.83/hr: `DS_QUANT=UD-Q8_K_XL`, `DS_ENGRAM=Q6_K`, `LLAMA_N_CPU_MOE=0`. UD-Q8_K_XL is
  the official release converted to GGUF: the same FP4 experts, the FP8 weights stored as BF16
  (KL divergence 0.005). Only the Engram table is Q6_K instead of FP8, as in all runs here.

Raw data in [results/](results/).

**Reference generations:** Axel Labs' exact pelican prompt ([prompts/pelican.txt](prompts/pelican.txt)),
thinking off. All are complete and animated. Sampling runs at temperature 1.0, so every run draws a
different picture; treat them as examples, not as a measurement.

| 1 GPU, ncmoe 28 (6,580 tokens) | 1 GPU, ncmoe 24 (5,912 tokens) |
|---|---|
| ![Pelican generated by UD-Q2_K_XL, 1 GPU, ncmoe 28](docs/pelican-UD-Q2_K_XL.svg) | ![Pelican generated by UD-Q2_K_XL, 1 GPU, ncmoe 24](docs/pelican-UD-Q2_K_XL-ncmoe24.svg) |
| **2 GPUs, ncmoe 4 (6,475 tokens)** | **2 GPUs + DSpark (5,789 tokens, 69 s)** |
| ![Pelican generated by UD-Q2_K_XL, 2 GPUs](docs/pelican-UD-Q2_K_XL-2gpu.svg) | ![Pelican generated by UD-Q2_K_XL, 2 GPUs with DSpark](docs/pelican-UD-Q2_K_XL-2gpu-dspark.svg) |
| **UD-Q4_K_XL, 3 GPUs + DSpark (5,626 tokens, 66 s)** | **UD-Q8_K_XL, 4 GPUs, all in VRAM (7,461 tokens, 156 s)** |
| ![Pelican generated by UD-Q4_K_XL, 3 GPUs with DSpark](docs/pelican-UD-Q4_K_XL-3gpu-dspark.svg) | ![Pelican generated by UD-Q8_K_XL, 4 GPUs](docs/pelican-UD-Q8_K_XL-4gpu.svg) |

**For comparison: Claude models, same prompt.** Generated 2026-12-13 by fresh Claude Code agents with
only the prompt above plus one line asking them to answer directly without tools, reasoning
effort `low` (the lowest setting; reasoning cannot be switched off completely for an agent). One
run each, so the same caveat applies: these are examples, not a measurement.

| Claude Opus 5.5 (65 s) | Claude Sonnet 5.5 (31 s) |
|---|---|
| ![Pelican generated by Claude Opus 5.5](docs/reference-opus-5.5.svg) | ![Pelican generated by Claude Sonnet 5.5](docs/reference-sonnet-5.5.svg) |
| **Claude Fable 5.2 (192 s)** | **Claude Haiku 5.5 (41 s)** |
| ![Pelican generated by Claude Fable 5.2](docs/reference-fable-5.2.svg) | ![Pelican generated by Claude Haiku 5.5](docs/reference-haiku-5.5.svg) |

Opus and Fable animate legs that connect the body to the pedals (Fable with thigh and shin
segments); Sonnet and Haiku, like all DeepSeek runs with thinking off, draw feet on the pedals
without working legs.

### Thinking on

Same prompt and pod settings as the UD-Q4_K_XL run above, but with thinking on
(`chat_template_kwargs: {"thinking_mode": "thinking", "reasoning_effort": N}`), three runs per effort:

```bash
scripts/axel_suite.py --label <label> --effort 75 --repeat 3 pelican
```

| | Thinking off | Effort 75 (high), 3 runs | Effort 100 (max), 3 runs |
|---|---|---|---|
| Output tokens (thinking + SVG) | 5,626 | 16,467 avg (13,606-19,611) | 47,338 avg (19,192-64,610) |
| Time per pelican | 66 s | 240 s avg | 844 s avg (up to 20 min) |
| Decode | 87.2 tok/s | 69.3 tok/s | 59.2 tok/s |
| DSpark drafts accepted | 88% | 71-72% | 49-72% |
| Legs drawn from the body to the pedals | no | 3/3 (but no natural movement) | 2/3 (run 1: mostly hidden behind the frame) |

Effort 100 adds shading and backgrounds but takes about 3.5 times longer than 75 on average (up
to 5 times). Long reasoning also lowers the draft acceptance, so decode drops to about 55 tok/s.
One effort 100 run used 64,610 of the 65,536 context tokens; set `LLAMA_CTX_SIZE=131072` or more for
effort 100. The thinking text of every run is in [results/](results/) (`pelican-N_reasoning.txt`).

**Animation check.** We stepped through each animation frame by frame and compared it with Axel
Labs' [pelican video](https://axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090/pelican.mp4):

- **Axel Labs** (thinking off): two straight legs from the belly to the pedals. The feet follow
  the pedals, but the legs have no knees, so the movement is stiff.
- **Our runs, thinking off:** none matches that. Q4_K_XL draws only feet that circle the crank,
  with no legs. The Q2 runs draw legs that hang from the body without following the pedals, or
  sticks that spin around the crank. The closest to Axel is **UD-Q8_K_XL on 4 GPUs**: two curved
  legs from the body to the pedals that bend while pedalling, but the feet stay near the crank
  hub instead of circling with the pedals.
- **2 GPUs + DSpark, 4 more runs** (same pod settings, thinking off, see below): the spinning
  sticks of the first run did not come back. Each run drew the legs differently: static legs with
  feet that circle separately, legs hanging from the body to the crank (like Axel and Q8), feet
  only, and in run 4 legs with knees that bend while pedalling. **So the leg quality is sampling
  luck at temperature 1.0, not a property of the quant or the setup.** Speed stayed the same:
  86.0 tok/s on average, 87% of drafts accepted, 78 s per pelican.
- **Effort 75:** legs are there in all three runs, but they don't move like legs.
- **Effort 100, run 2** is the best DeepSeek pelican: bent legs that push the pedals with a
  natural movement, close to the Opus result. It took 1,070 s for 58,213 tokens.

2 GPUs + DSpark, UD-Q2_K_XL, thinking off, four more runs
(`scripts/axel_suite.py --label <label> --repeat 4 pelican`):

<table>
<tr><td align="center"><b>Run 1</b><br><img src="docs/pelican-UD-Q2_K_XL-2gpu-dspark-rep1.svg" width="190" alt="Pelican, 2 GPUs with DSpark, thinking off, run 1"></td><td align="center"><b>Run 2</b><br><img src="docs/pelican-UD-Q2_K_XL-2gpu-dspark-rep2.svg" width="190" alt="Pelican, 2 GPUs with DSpark, thinking off, run 2"></td><td align="center"><b>Run 3</b><br><img src="docs/pelican-UD-Q2_K_XL-2gpu-dspark-rep3.svg" width="190" alt="Pelican, 2 GPUs with DSpark, thinking off, run 3"></td><td align="center"><b>Run 4</b><br><img src="docs/pelican-UD-Q2_K_XL-2gpu-dspark-rep4.svg" width="190" alt="Pelican, 2 GPUs with DSpark, thinking off, run 4"></td></tr>
</table>

**Recommendation for DeepSeek-V4.1-Flash:**

| Use | Setting |
|---|---|
| Everyday use, speed | Thinking off (`"thinking_mode": "chat"`): 87 tok/s on 3 GPUs, answers in about a minute |
| Best quality for hard tasks | Thinking on, `reasoning_effort` 100, with `LLAMA_CTX_SIZE=131072`. Close to Opus, but 15-20 minutes per answer like this one |
| Effort 75 | Not worth it here: 3.5 times slower than thinking off without a clearly better result |

<table>
<tr><td align="center"><b>Effort 75, run 1</b><br><img src="docs/pelican-UD-Q4_K_XL-think75-1.svg" width="260" alt="Pelican, thinking effort 75, run 1"></td><td align="center"><b>Effort 75, run 2</b><br><img src="docs/pelican-UD-Q4_K_XL-think75-2.svg" width="260" alt="Pelican, thinking effort 75, run 2"></td><td align="center"><b>Effort 75, run 3</b><br><img src="docs/pelican-UD-Q4_K_XL-think75-3.svg" width="260" alt="Pelican, thinking effort 75, run 3"></td></tr>
<tr><td align="center"><b>Effort 100, run 1</b><br><img src="docs/pelican-UD-Q4_K_XL-think100-1.svg" width="260" alt="Pelican, thinking effort 100, run 1"></td><td align="center"><b>Effort 100, run 2</b><br><img src="docs/pelican-UD-Q4_K_XL-think100-2.svg" width="260" alt="Pelican, thinking effort 100, run 2"></td><td align="center"><b>Effort 100, run 3</b><br><img src="docs/pelican-UD-Q4_K_XL-think100-3.svg" width="260" alt="Pelican, thinking effort 100, run 3"></td></tr>
</table>

### Axel Labs tests

Same tests as Axel Labs, measured the same way ([scripts/axel_suite.py](scripts/axel_suite.py)):

| Test | 1 GPU, ncmoe 28 | 1 GPU, ncmoe 24 | 2 GPUs, ncmoe 4 | **2 GPUs + DSpark** | **Q4_K_XL, 3 GPUs + DSpark** | Q8_K_XL, 4 GPUs, all in VRAM | Axel Labs (original weights, RTX 4090) |
|---|---|---|---|---|---|---|---|
| Pelican SVG, decode | 24.8 tok/s, TTFT 6.1 s | 25.5 tok/s | 55.4 tok/s, TTFT 0.9 s, 118 s total | **85.0 tok/s, TTFT 1.1 s, 69 s total**, 86% drafts accepted | **87.2 tok/s, TTFT 1.7 s, 66 s total**, 88% accepted | 48.1 tok/s, TTFT 0.9 s, 156 s total | 78.8 tok/s, TTFT 4.5 s, 92 s total |
| 18 short prompts × 256 tokens, pooled decode | 25.0 tok/s | 27.0 tok/s | 59.1 tok/s | **65.6 tok/s**, 51% accepted | **67.5 tok/s**, 53% accepted | 48.9 tok/s | 42.8 tok/s |
| Retrieval, 60,677-token log (64K context) | 3/3, prompt 218 tok/s, TTFT 279 s | 3/3, prompt 228 tok/s, TTFT 268 s | 3/3, prompt 912 tok/s, TTFT 68 s | **3/3**, prompt 824 tok/s, TTFT 75 s, decode 80.9 tok/s | **3/3**, prompt 683 tok/s, TTFT 90 s, decode 73.0 tok/s | 3/3, prompt 2,113 tok/s, TTFT 30 s, decode 47.4 tok/s | |
| Retrieval, 130,333-token log (128K context) | | 3/3, prompt 198 tok/s, TTFT 658 s, decode 21.7 tok/s | not run | not run | not run | not run | 127,993 tokens, TTFT 197 s, 3/3 |

Our 18 short prompts are our own ([prompts/short.json](prompts/short.json)); Axel Labs did not
publish theirs. Our log is generated the way theirs is described.

Other measurements:

| Test | 1 GPU, ncmoe 28 | 1 GPU, ncmoe 24 | 2 GPUs, ncmoe 4 | **2 GPUs + DSpark** | **Q4_K_XL, 3 GPUs + DSpark** | Q8_K_XL, 4 GPUs, all in VRAM |
|---|---|---|---|---|---|---|
| GSM8K, 20 questions, reasoning effort 50 ([scripts/eval.py](scripts/eval.py)) | 20/20, 23.4 tok/s | 20/20, 29.8 tok/s | 20/20, 57.4 tok/s | **20/20, 68.9 tok/s**, 54% accepted | **20/20, 71.6 tok/s**, 52% accepted | 20/20, 48.7 tok/s |
| `scripts/bench.sh`, 2,068-token prompt, warm | prompt 209, decode 24 tok/s | prompt 195, decode 27 tok/s | prompt 1,031, decode 54 tok/s | prompt 1,013, decode 49-62 tok/s (random words, hard to draft) | prompt 957, decode 55-58 tok/s | prompt 2,068, decode 48 tok/s (4,116-token prompt) |
| VRAM used | | ~95% of 96 GB, also with 128K context | fits after `--tensor-split 55,45` | fits | 88/93/79 GiB of 96 | not measured; about 300 GiB of weights over 4 × 95 GiB |
| Download | 334.8 GB, 347 s, **965 MB/s** | (same pod) | 334.8 GB, about 23 min, about 240 MB/s | 342.8 GB with drafter, 22.5 min, 254 MB/s | 467.2 GB, **149 s, 3,136 MB/s** | 466.9 GB, 335 s, 1,394 MB/s |
| Model load | 5.5 min | 6 min | 21 s (files still in the page cache) | 20 s | 37 s | about 4 min |
| Cost per hour | $2.75 | $2.75 | $5.44 | $5.44 | $8.14 | $10.83 |

**On one 96 GB card, use `LLAMA_N_CPU_MOE=24`:** 3-27% faster than 28 depending on the test, same
accuracy, and it still fits with 128K context. 23 does not fit.

**Two cards are about 2.2× faster for 2× the price,** so the cost per generated token is about
the same, and prompts are read 4-5× faster. Almost all experts sit in VRAM, and the 377 GB of RAM
hold the whole Engram table in the page cache.

**Everything in VRAM is not faster.** UD-Q8_K_XL on 4 GPUs decodes at 48 tok/s, slower than
UD-Q2_K_XL on 2 GPUs (55-59 tok/s) and far behind 2 GPUs + DSpark (66-85 tok/s). llama.cpp splits
the layers across the cards, so for each token one GPU works while the others wait: more cards add
memory, not decode speed. Q8_K_XL also reads more data per token (BF16 instead of Q8_0 or Q2 for
the non-expert weights). Only prompt reading gains: 2,100 tok/s, 2.5 times faster.

**DSpark adds 11-53% on top, at no extra cost per hour.** The gain depends on how predictable the
text is: 86% of drafted tokens were accepted for the SVG (+53%), about 50% for prose, code and
math answers (+11-20%). With it, the 2-GPU pod beats both Axel Labs numbers: 85 vs 79 tok/s for the
pelican and 66 vs 43 tok/s for the short prompts. This is the recommended setup for UD-Q2_K_XL. The DSpark run
used `LLAMA_N_CPU_MOE=6` instead of 4 to make room for the drafter; it was not measured without
the drafter at 6.

The first few requests after a boot are slow on the 1-GPU pod while the experts and Engram rows
are read from disk into the page cache. Send a warm-up request before measuring.

RunPod warns about high memory use (~94% of 175 GiB) on the 1-GPU pod after loading. That is mostly
page cache of the mapped model files, which the kernel can drop, so it is not an out-of-memory risk.

**UD-Q4_K_XL on 3 GPUs is as fast as Q2 on 2 GPUs** (87 vs 85 tok/s for the pelican, 68 vs 66 for
short prompts), with weights much closer to the original (KL 0.009 instead of 0.138), at 1.5× the
price per hour. Its pelican still drew feet at the pedals but no legs, so one picture per run does
not show a quality difference; thinking stayed off in all runs, as in Axel Labs' test.

**Cost:** the first 1-GPU run (download, load, all tests at 28) took about 50 minutes and cost about
**$2.15**: about $0.27 for the download and $0.25 for loading. The whole 1-GPU session with three
configurations took about 1 h 45 min, about **$4.80**. The 2-GPU pod ran about 45 minutes for
about **$4**, half of it for the slower download, and the DSpark pod about the same. The Q4 pod ran
about 25 minutes, about **$3.40**; a first attempt that never started (see below) added about $1.50.

To compare another quant or setting, run both scripts with a new label and compare
`results/<label>/summary.json`:

```bash
export BASE_URL=https://<pod-id>-8000.proxy.runpod.net LLAMA_API_KEY=...
scripts/axel_suite.py --label <quant>-ncmoe<N>      # pelican, short, needle (~15 min)
scripts/eval.py --label <quant>-ncmoe<N>-n20 -n 20  # GSM8K (~5 min)
scripts/eval.py --compare
```

## Setup

### 1. Create the template (once)

Or skip this step and use the [public template](https://console.runpod.io/hub/template/yyvado2r7r?ref=nqca85x5).

RunPod → Templates → New Template:

| Setting | Value |
|---|---|
| Container image | `ghcr.io/ggml-org/llama.cpp:server-cuda-b13186` |
| Container start command | see below |
| Container disk | 20 GB |
| Volume disk | **400 GB**, mounted at `/workspace` |
| Expose HTTP ports | `8000`, label `api`; `3080`, label `dsh` (only for [DeepSeek Harness](#deepseek-harness-on-the-pod) with `DSH_BIND=proxy`) |
| Expose TCP ports | `22`, label `ssh` (only for SSH) |
| Environment variables | `LLAMA_API_KEY`, plus any [others](#environment-variables) you want to offer |

Container start command. It must be this JSON form, because the image's own entrypoint is
`llama-server` and has to be replaced:

```json
{"entrypoint": ["bash", "-c"], "cmd": ["curl -fsSL https://raw.githubusercontent.com/AWolf81/runpod-deepseek-v41-flash/main/start.sh -o /start.sh && exec bash /start.sh"]}
```

The pod loads `start.sh` from `main` on every boot. Replace `main` with a tag or commit to pin it.

Or with [runpodctl](https://docs.runpod.io/runpodctl/overview):

```bash
runpodctl template create \
  --name "deepseek-v41-flash v0.3.0" \
  --image ghcr.io/ggml-org/llama.cpp:server-cuda-b13186 \
  --container-disk-in-gb 20 --volume-in-gb 400 --volume-mount-path /workspace \
  --ports "8000/http,3080/http,22/tcp" --port-labels "8000=api,3080=dsh,22=ssh" \
  --env '{"LLAMA_API_KEY":"{{ RUNPOD_SECRET_LLAMA_API_KEY }}","DS_DRAFT":"Q8_0","LLAMA_N_CPU_MOE":"6","LLAMA_LOAD_MODE":"none","LLAMA_EXTRA_ARGS":"--tensor-split 55,45 -b 2048 -ub 1024","LLAMA_CTX_SIZE":"262144","GPU_PRICE_PER_HR":"5.44"}' \
  --docker-entrypoint "bash,-c" \
  --docker-start-cmd "curl -fsSL https://raw.githubusercontent.com/AWolf81/runpod-deepseek-v41-flash/main/start.sh -o /start.sh && exec bash /start.sh" \
  --readme "$(cat runpod-template.md)"
```

These variables are the recommended [2 GPUs + DSpark](#speculative-decoding-dspark) setup; deploy
the template with 2 GPUs. For 1 GPU, remove `DS_DRAFT`, `LLAMA_LOAD_MODE` and `LLAMA_EXTRA_ARGS` and set
`LLAMA_N_CPU_MOE=24` and `LLAMA_CTX_SIZE=131072` when you create the pod. Without any of them, `start.sh` falls back to its
1-GPU defaults (`LLAMA_N_CPU_MOE=28`, no drafter).

Run it from the repo root: [runpod-template.md](runpod-template.md) is the README shown in RunPod
when someone picks the template. To refresh it on an existing template:
`runpodctl template update <template-id> --readme "$(cat runpod-template.md)"`.

GPU compatibility (including the allowed CUDA versions) cannot be set with `runpodctl template`;
set it in the web console (Templates → Edit →
GPU Compatibility):

- **Recommended GPUs:** RTX PRO 6000.
- **Advanced compatibility settings:**
  - Allowed CUDA versions: 12.8 and newer only (the image needs a 12.8+ driver).
  - Minimum vRAM: 96 GB. RunPod checks this per GPU, not per pod, so it cannot require two cards;
    the GPU count is chosen when deploying. 96 allows only RTX PRO 6000 class and larger.
  - Minimum RAM: 150 GB (~127 GB of experts live in system RAM at `LLAMA_N_CPU_MOE=28`).

`{{ RUNPOD_SECRET_LLAMA_API_KEY }}` reads a RunPod secret named `LLAMA_API_KEY` (Settings →
Secrets). Use an upper-case secret name: the template editor's secret picker did not find a
lower-case one. You can also type the key in when you create the pod. The template does not
set `HF_TOKEN`, so deploying never fails on a missing secret; add it when you create the pod
(a token or `{{ RUNPOD_SECRET_HF_TOKEN }}`) if you want higher Hugging Face rate limits. The
Unsloth repo is public.

Use the **volume disk**, not a network volume. Engram rows are read from disk during generation,
and the latency of a network volume would slow down decoding.

### 2. Create a pod

Pods → Deploy → **2× RTX Pro 6000** (96 GB VRAM each) → select the template →
**Edit Template** → set the environment variables for this pod. The host's driver has to support
CUDA 12.8 or newer.

Or with runpodctl. A template cannot store the minimum CUDA version for runpodctl, so pass it
here:

```bash
runpodctl pod create \
  --template-id <template-id> \
  --gpu-id "NVIDIA RTX PRO 6000 Blackwell Server Edition" \
  --gpu-count 2 \
  --min-cuda-version 12.8 \
  --name deepseek-v41-flash \
  --wait-for running
```

`--gpu-id "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"` is the other 96 GB variant.
For one GPU use `--gpu-count 1` and the 1-GPU variables above. `--env` replaces all of the
template's variables instead of adding to them, so repeat `LLAMA_API_KEY` (and `HF_TOKEN` if you
use one) when you pass `--env`. Download speed depends on the machine: 965 MB/s on the first test pod, 190-240 MB/s on
the next two, with and without `HF_TOKEN`.

The console's newer deploy page may not apply the template's volume and asks you to create
storage ("Nothing mounted at the template's path"). Pick **Volume disk** (labelled "Legacy"),
**400 GB**, mounted at `/workspace`. Global and network volumes are network storage: slower for
the Engram reads during generation, and the global volume also bills per request. `runpodctl pod
create --template-id ...` applies the template's volume without asking.

The first boot downloads 335 GB and then loads the model. The pod log shows the progress once a
minute, and at the end:

```
[start] <time> download end: <GB> in <seconds>, avg <MB/s>
[start] <time> GPU cost of the download: ~$<cost> at $2.69/hr (GPU_PRICE_PER_HR)
```

On the first test pod this took 347 s (965 MB/s), and loading took another 5.5 minutes.

**With a RAM filter (REST API).** RunPod assigns system RAM per GPU, and neither the deploy page
nor `runpodctl pod create` can filter on it. The REST API can, with `minRAMPerGPU` (GB per GPU):

```bash
curl -X POST https://rest.runpod.io/v1/pods \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"templateId":"<template-id>","name":"deepseek-v41-flash","cloudType":"SECURE",
       "gpuTypeIds":["NVIDIA RTX PRO 6000 Blackwell Server Edition","NVIDIA RTX PRO 6000 Blackwell Workstation Edition"],
       "gpuCount":2,"minRAMPerGPU":100,"allowedCudaVersions":["12.8","12.9","13.0"]}'
```

Use `"gpuCount":1,"minRAMPerGPU":150` for one GPU: at `LLAMA_N_CPU_MOE=24` about 110 GB of experts
live in system RAM, and the Engram table runs faster when it fits in the page cache too. With
2 GPUs only 6 expert layers are in RAM. Our 2-GPU pods had 377 and 566 GB.

### 3. Test it

`/health` answers 200 when the model is ready. Then:

```bash
export LLAMA_API_KEY=...
export BASE_URL=https://<pod-id>-8000.proxy.runpod.net

curl "$BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

Any OpenAI-compatible client can use `$BASE_URL/v1`. llama-server's chat web UI is at
`$BASE_URL/` and asks for the API key. **Turn streaming on:** the RunPod proxy closes
a request that has not answered after 100 seconds (HTTP 524), and a long non-streamed answer takes
longer than that.

### Environment variables

| Variable | Default | |
|---|---|---|
| `LLAMA_API_KEY` | none, **required** | The proxy URL is public. Create one with `openssl rand -hex 32` |
| `HF_TOKEN` | not set | Optional. Only raises Hugging Face rate limits |
| `DS_REPO` | `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | GGUF repo. 1017: `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`. Use a new volume when you switch: both use the same folders |
| `DS_QUANT` | `UD-Q2_K_XL` | Folder name in the GGUF repo, see [Quants](#quants) |
| `LLAMA_N_CPU_MOE` | `28` | See [Tuning](#tuning) |
| `LLAMA_CTX_SIZE` | `65536` (template: `262144`) | Shared by all parallel slots. 256K tested on 2 GPUs, 128K on 1 GPU |
| `LLAMA_EXTRA_ARGS` | none | More llama-server flags, split on spaces |
| `LLAMA_THREADS` | the pod's vCPU count | |
| `LLAMA_LOAD_MODE` | `mmap` (template: `none`) | `none`: experts in pinned RAM, prompts read 1.6× faster on 2 GPUs, see [Prompt processing](#prompt-processing-prefill-since-v021). Not tested on 1 GPU |
| `LLAMA_REASONING_EFFORT` | `75` | 1-100. low = 50, medium = 62, high = 75, max = 100 |
| `GPU_PRICE_PER_HR` | `2.69` | Only used for the cost line in the log |
| `DS_DRAFT` | none | `Q8_0` (7.98 GB) or `BF16` (8.51 GB): DSpark drafter for speculative decoding, see [below](#speculative-decoding-dspark) |
| `LLAMA_DRAFT_N_MAX` | `3` | Tokens drafted per step (1-5) |
| `DS_ENGRAM` | none | `Q6_K`, `Q5_K` or `IQ4_NL`: separate Engram table instead of the quant's own, required for Q3/Q4/Q8, see [Quants](#quants) |
| `DS_FORCE_DOWNLOAD` | `0` | `1` checks the files against Hugging Face again |
| `PUBLIC_KEY` | set by RunPod | Starts SSH, see below |
| `DSH_VERSION`, `DSH_BIND`, `DSH_SKILLS`, … | not set | Optional DeepSeek Harness agent on the pod, see [Agents](#agents-deepseek-harness-on-the-pod-or-opencode-on-your-computer) |

[.env.example](.env.example) lists the common ones.

llama-server also reads `LLAMA_ARG_*` variables (for example `LLAMA_ARG_CTX_SIZE`), but
`start.sh` passes most of those settings as flags, and flags win. Use the variables above, and
`LLAMA_EXTRA_ARGS` for anything else.

### SSH (optional)

RunPod sets `PUBLIC_KEY` from the SSH keys in your account. `start.sh` then installs and starts
`sshd` (key login only). Expose TCP port 22 and use the "SSH over exposed TCP" command from the
Connect tab. Each fresh container creates new host keys, so your client may report a changed host
key after a stop and start.

## Agents: DeepSeek Harness on the pod, or opencode on your computer

The pod serves an OpenAI-compatible API, so two kinds of agent can use it:

| | DeepSeek Harness on the pod (since v0.3.0) | opencode (or another agent) on your computer |
|---|---|---|
| Runs | on the pod, next to llama-server | on your machine |
| Its tools (shell, files) act on | the pod: `/workspace/projects` | your machine and your local repo |
| Talks to the model | over `127.0.0.1`, no proxy, no 100 s limit | over the RunPod proxy, streaming |
| Setup | `DSH_VERSION` when you create the pod | a provider entry in `opencode.json` |
| Use it from | a browser (SSH tunnel or proxy URL), or SSH in a terminal | your terminal |

Use opencode when the code lives on your computer. Use DeepSeek Harness when the agent should work
on the pod, for example to clone a repo there, run long jobs, or keep working when your laptop is
off. Both can run at the same time. opencode cannot drive DeepSeek Harness: they are two separate
agents that share the model.

### DeepSeek Harness on the pod

[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`) is DeepSeek's open-source
agent (MIT, developer preview). Set `DSH_VERSION` when you create the pod and `start.sh` installs
Node.js and `dsh` on the volume disk (~1 GB, about one minute; later boots reuse it), points it at
llama-server and starts its web UI once the model is loaded. llama-server starts as before; if
`dsh` fails, the API keeps running.

| Variable | Default | |
|---|---|---|
| `DSH_VERSION` | not set (off) | npm version of `@deepseek-ai/dsh`, tested: `0.3.0-rc.4`. Pin a version: dsh is a developer preview and its config format still changes |
| `DSH_BIND` | `local` | `local`: web UI on `127.0.0.1`, reach it over an SSH tunnel. `proxy`: on the RunPod proxy URL `https://<pod-id>-3080.proxy.runpod.net` |
| `DSH_PORT` | `3080` | Web UI port. For `proxy`, the template must expose it as an HTTP port (the template does) |
| `DSH_SKILLS` | not set | `strix`: install the [Strix](https://github.com/usestrix/strix) security-testing skills, see below |
| `STRIX_REF` | `cd443ceb…` (2026-12-22) | Commit of usestrix/strix to take the skills from |
| `DSH_NODE_VERSION` | `v24.24.0` | Node.js release (dsh 0.3 needs ≥ 24.22.3); the download is checked against its SHA-256 |
| `DSH_WORKDIR` | `/workspace/projects` | The agent's working folder |

What `start.sh` sets up:

- Node.js, `dsh` and its home (`DSH_HOME=/workspace/dsh/home`: sessions, settings, skills) live in
  `/workspace/dsh`, so they survive a pod restart. Terminating the pod deletes them.
- The patch files of the `web` and `headless` profiles
  (`/workspace/dsh/home/profiles/<profile>/cordis.patch.yml`) get a provider `runpod`
  (`http://127.0.0.1:8000/v1`, key from `LLAMA_API_KEY`) as the default model. The context size is
  read from llama-server (`LLAMA_CTX_SIZE` divided by its parallel slots). `start.sh` updates the
  files on each boot until you change them (in the web UI or by hand); then it leaves them alone and
  logs that. Delete a file to get the defaults back on the next boot.
- **Thinking** is off by default, as recommended for everyday use (`thinking_mode: chat`). Choose
  `high` in the model picker to turn it on (`thinking_mode: thinking`). The effort itself stays at
  `LLAMA_REASONING_EFFORT`.
- `/etc/profile.d/dsh.sh` (root only) puts `dsh`, `DSH_HOME` and `LLAMA_API_KEY` into SSH logins.
- The log shows `[dsh]` lines, including the login URL with its token:
  `[dsh] dsh web: http://127.0.0.1:3080/?token=...`. Also in `/workspace/dsh/dsh.log`.

**From a browser over SSH (`DSH_BIND=local`, the default).** The web UI listens only on the pod
itself, so nothing new is exposed. Tunnel it with the SSH command from the Connect tab plus `-L`:

```bash
ssh -L 3080:127.0.0.1:3080 root@<ip> -p <port> -i ~/.ssh/id_ed25519
```

Then open the URL with the token from the log (`http://127.0.0.1:3080/?token=...`) on your
computer. Without the token the UI answers 401.

**From a browser over the RunPod proxy (`DSH_BIND=proxy`).** No SSH needed. The log prints
`https://<pod-id>-3080.proxy.runpod.net/?token=...`. The proxy URL is public, so the token is the
only lock: anyone who has the URL can run shell commands on your pod. Do not share it or paste it
into screenshots. With `proxy`, the SSH tunnel above does not work.

**In a terminal over SSH.** Log in with SSH and run one task:

```bash
cd /workspace/projects
dsh --profile headless "clone https://github.com/<you>/<repo> and run its tests"
```

The answer goes to stdout. `--json` prints the run as events, `--session-id <id>` continues a
session. dsh asks before risky actions in the web UI; `--permission-mode` and `--approval-policy`
choose what a headless run may do (`dsh --profile headless --help`). The agent runs as root on the
pod: give it a pod with nothing you would mind losing.

**Strix skills (`DSH_SKILLS=strix`).** Copies the nine skills from
[usestrix/strix](https://github.com/usestrix/strix/tree/main/skills) (Apache-2.0) to
`/workspace/dsh/home/skills`, where dsh finds them (OWASP Top 10, web app, API and code security
testing, fixing findings, CI scanning). Every one of them drives the `strix` CLI, and the CLI needs a
Docker daemon for its sandbox, which a RunPod pod does not have. On the pod, the skills can only
use Strix Cloud (`strix cloud ...`, an app.strix.ai account; install the CLI with
`pipx install strix-agent`). For the free, self-hosted scans, run Strix on a machine with Docker and
point it at this pod: `STRIX_LLM=openai/deepseek-v4.1-flash`,
`LLM_API_BASE=https://<pod-id>-8000.proxy.runpod.net/v1`, `LLM_API_KEY=$LLAMA_API_KEY` (not
tested). Some of the skills failed third-party audits on skills.sh. Only test systems you are
allowed to test.

Tested 2026-12-23 in the `server-cuda-b13186` image with a stand-in for llama-server (no GPU):
install, second boot without reinstall, the provider and API key, `thinking_mode: chat`, the
headless run from an SSH-style login shell, both bind modes (401 without the token), profile files
left alone after a change, and the Strix skills in the system prompt. **Not yet tested with the
real model on a GPU pod**, nor tool calls through dsh.

### opencode on your computer

[opencode](https://opencode.ai) talks to any OpenAI-compatible server. Add the pod as a provider in
`opencode.json` (in your project or `~/.config/opencode/`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "runpod": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "RunPod DeepSeek-V4.1-Flash",
      "options": {
        "baseURL": "https://<pod-id>-8000.proxy.runpod.net/v1",
        "apiKey": "{env:LLAMA_API_KEY}"
      },
      "models": {
        "deepseek-v4.1-flash": {
          "name": "DeepSeek-V4.1-Flash",
          "tool_call": true,
          "limit": { "context": 65536, "output": 32768 }
        }
      }
    }
  }
}
```

Then `export LLAMA_API_KEY=...`, start `opencode` and pick `runpod/deepseek-v4.1-flash` with
`/models`. Set `limit.context` to the context of one slot (`curl -H "Authorization: Bearer
$LLAMA_API_KEY" $BASE_URL/props`, `default_generation_settings.n_ctx`). opencode streams, so the
proxy's 100 s limit does not apply. Its tools run on your computer; the pod only generates text.
This works the same for other agents that accept an OpenAI-compatible base URL. Not tested yet.

## Quants

Sizes and KL divergence to DeepSeek's reference from
[Unsloth's guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash). "Weights" is everything
except the Engram table, which stays on disk and in the page cache.

| Unsloth quant | Download | Weights (RAM+VRAM) | KL (wiki) | Pod |
|---|---|---|---|---|
| UD-IQ1_S   | 233 GB | 122 GB | 0.457 | 1× RTX PRO 6000 |
| UD-Q2_K_XL | 335 GB | 200 GB | 0.138 | **default**: 1× or 2× RTX PRO 6000 |
| UD-IQ3_XXS | 395 GB | 234 GB | 0.063 | 2×, needs a ~450 GB volume |
| UD-IQ3_S   | 424 GB | 262 GB | 0.032 | 3× |
| **UD-Q4_K_XL + `DS_ENGRAM=Q6_K`** | **459 GB** | **298 GB** | 0.009 | **3×, closest to the original weights** |
| UD-Q8_K_XL + `DS_ENGRAM=Q6_K` | 467 GB | 306 GB | 0.005 | 4× with everything in VRAM; slower than Q4_K_XL (see [Results](#results)) |

UD-Q4_K_XL keeps DeepSeek's original MXFP4 experts byte for byte; only the other weights are Q8_0.
UD-Q8_K_XL (BF16 for those) is 7.7 GB bigger and only slightly closer (KL 0.005).

UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL ship their Engram table as MXFP8, which mainline llama.cpp
reads wrongly without an error. Set `DS_ENGRAM=Q6_K` (or `Q5_K`, `IQ4_NL`): `start.sh` then
downloads that table from the repo's `engram/` folder instead of the quant's own table shard and
loads it with `--ple`. Checked locally with the real headers: llama.cpp skips the missing MXFP8
shard, loads the Q6_K table and keeps the MXFP4 experts.

### Closest to Axel Labs: UD-Q4_K_XL on 3 GPUs

3× RTX PRO 6000 (288 GB VRAM, 471 GB RAM, $8.07/hr), **500 GB volume**:

```bash
runpodctl pod create \
  --template-id <template-id> \
  --gpu-id "NVIDIA RTX PRO 6000 Blackwell Server Edition" --gpu-count 3 \
  --min-cuda-version 12.8 --volume-in-gb 500 \
  --env '{"LLAMA_API_KEY":"{{ RUNPOD_SECRET_LLAMA_API_KEY }}","HF_TOKEN":"{{ RUNPOD_SECRET_HF_TOKEN }}","DS_QUANT":"UD-Q4_K_XL","DS_ENGRAM":"Q6_K","DS_DRAFT":"Q8_0","LLAMA_N_CPU_MOE":"5","LLAMA_EXTRA_ARGS":"--tensor-split 40,30,30","GPU_PRICE_PER_HR":"8.14"}' \
  --name deepseek-v41-flash-q4
```

**Caution:** a pod created with this command on 2026-12-13 never started. RunPod kept logging
`waiting for network storage ... volume must exist`, so `--volume-in-gb 500` probably did not
create the volume disk. Until that is clear, deploy from the console instead: 3× RTX PRO 6000, the
template, **Volume disk 500 GB** at `/workspace`, and the variables above under Edit Template.

The download is 467 GB with the drafter. Every layer holds 7.22 GB of experts. Tested on
2026-12-13, see [Results](#results):

- `LLAMA_N_CPU_MOE=5`, `--tensor-split 40,30,30`: works, VRAM 88/93/79 GiB. **Use this.**
- `LLAMA_N_CPU_MOE=4`, `40,30,30` or `40,28,32`: the drafter's 4.9 GB buffer no longer fits on the
  first GPU (`unable to allocate CUDA0 buffer`).
- `LLAMA_N_CPU_MOE=4`, `--tensor-split 38,29,33`: loads, VRAM 88/92/86 GiB after the tests. The
  pelican was faster (90.8 tok/s), but short prompts (59.1), the 60K prompt (522 tok/s) and GSM8K
  (62.3) were slower than at 5, so 5 is the better setting.

VRAM grows by a few GiB after the first requests (CUDA memory pool, drafter state); leave 3-4 GiB
free per GPU after loading.

### Long context: 256K on 2 GPUs

The unchanged v0.1.0 template on a fresh 2-GPU pod (361 GB RAM, 64 vCPUs), then with
`LLAMA_CTX_SIZE=262144`. Needle test as above (three values hidden in a synthetic log), thinking
on at effort 50:

| Prompt | Prompt speed | Time to first token | Decode | Found | VRAM GPU 0 / GPU 1 |
|---|---|---|---|---|---|
| idle | | | | | 93,097 / 93,087 MiB |
| 7,770 tokens | 567 tok/s | 14 s | 71.3 tok/s | 3/3 | 93,177 / 93,163 MiB |
| 101,903 tokens | 606 tok/s | 169 s | 73.3 tok/s | 3/3 | 93,181 / 93,163 MiB |
| **256,761 tokens** | 565 tok/s | **456 s** | 63.6 tok/s | **3/3** | 93,183 / 93,163 MiB |

Each card has 97,887 MiB. The KV cache for 256K is allocated at startup and costs little (about
4.7 GB stay free per card); a 257K prompt adds less than 100 MiB. Long prompts are slow to read:
about 570 tok/s, so 257K tokens take 7.6 minutes before the first answer token. With 64K context
the same pod ran the pelican at 88.3 tok/s (8,460 tokens, 87% drafts accepted). The template sets
`LLAMA_CTX_SIZE=262144` since v0.1.1.

## Benchmark

```bash
BASE_URL=https://<pod-id>-8000.proxy.runpod.net LLAMA_API_KEY=... scripts/bench.sh
```

It prints prompt and decode tok/s as measured by the server. `PROMPT_TOKENS="512 4096 16384"`,
`GEN_TOKENS` and `RUNS` change the workload. It needs `curl` and `jq`.

[scripts/axel_suite.py](scripts/axel_suite.py) and [scripts/eval.py](scripts/eval.py) measure
quality and speed in a repeatable way, see [Results](#results). Both use only the Python standard
library and send their own User-Agent, because RunPod's proxy rejects Python's default one
(Cloudflare error 1010).

## Tuning

### `LLAMA_N_CPU_MOE`

The routed experts of the first N of the 40 layers stay in system RAM. Lower means more layers on
the GPU and faster decode. Weights only, calculated from the tensor sizes of UD-Q2_K_XL:

| N | Experts in RAM | Weights on the GPU | |
|---|---|---|---|
| 40 | 190 GB | 9.0 GiB | does not fit the RAM |
| 32 | 148 GB | 47.7 GiB | |
| **28** | 127 GB | 67.5 GiB | default, safe first boot |
| 26 | 116 GB | 77.6 GiB | |
| 25 | 111 GB | 82.6 GiB | |
| **24** | 106 GB | 87.1 GiB | **tested best for this card**: ~95% VRAM, fits 128K context |
| 23 | 101 GB | 91.6 GiB | does not fit with the buffers |
| 22 | 96 GB | 96.1 GiB | does not fit |

The card has about 95.6 GiB. The KV cache adds only about 0.9 GiB at 64K context. Compute buffers
come on top and have to be measured on the pod.

1. Boot with 28, send a long prompt, and read the used memory in `nvidia-smi`.
2. Lower N one step at a time (4.5-5.4 GB per layer) until 3-5 GiB are free. Change it under
   **Edit Pod**. The pod restarts, but the model stays on the volume disk.
3. Run `scripts/bench.sh` after each step. If loading fails with an out-of-memory error, raise N by 1.

### Two GPUs

On a 2× RTX PRO 6000 pod (192 GB VRAM, 377 GB RAM), set `LLAMA_N_CPU_MOE=4` and
`LLAMA_EXTRA_ARGS=--tensor-split 55,45`. llama.cpp splits the layers evenly by count, but the later
layers are bigger, so without the split the second GPU needs 97 GiB and loading fails with
`unable to allocate CUDA1 buffer`. Lower N further only if both GPUs keep a few GiB free.
Three cards (288 GB VRAM) would hold all experts (`LLAMA_N_CPU_MOE=0`) and were not tested.

### Speculative decoding (DSpark)

DeepSeek ships a small block drafter with V4.1, and Unsloth converted it to GGUF
(`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, 1017 has its own). With `DS_DRAFT=Q8_0`, `start.sh` downloads it next
to the quant and runs llama-server with `--spec-type draft-dspark --spec-draft-n-max 3`. Unsloth
reports 1.3-1.5× faster decoding; on the 2-GPU pod it was 1.1-1.5× depending on the text, see
[Results](#results).

The drafter needs about 8 GB of VRAM plus its own buffers, and it has to span the same GPUs as the
model. Raise `LLAMA_N_CPU_MOE` by about 2 to make room: `6` on two GPUs (tested), `26` on one (not
tested). `bench.sh` sends random words, which the drafter cannot predict, so use
`scripts/axel_suite.py` or real prompts to judge it.

### Other settings

- **`LLAMA_CTX_SIZE`:** `131072` works with `LLAMA_N_CPU_MOE=24` (tested). A 130K-token prompt takes
  ~11 minutes to read at ~200 tok/s; the scripts send `return_progress` so the RunPod proxy keeps
  the request open.
- **`LLAMA_THREADS`:** vCPUs are usually hyperthreads. The test pod had 32; try `16` against the
  default.
- **`LLAMA_LOAD_MODE=none`:** loads the experts into pinned RAM instead of mapping the file. Uploads
  to the GPU are faster: prompts read 1.6× faster on 2 GPUs, 2.4× together with `-ub 1024`, see
  [Prompt processing](#prompt-processing-prefill-since-v021). Engram reads cannot push experts out
  of the page cache. The Engram table itself stays on disk. Not tested on 1 GPU, where about 110 GB
  of experts would be pinned.
- **`-b`/`-ub` (in `LLAMA_EXTRA_ARGS`):** a larger ubatch reads prompts faster but needs larger
  compute buffers, so raise `LLAMA_N_CPU_MOE` if loading fails with `failed to allocate compute pp
  buffers`. Tested values in [Prompt processing](#prompt-processing-prefill-since-v021).
- **`LLAMA_EXTRA_ARGS=--moe-cache-mib 8192`:** keeps the most used RAM experts in a GPU cache. It
  competes with a lower N for the same VRAM, so benchmark both. See `docs/moe-cache.md` in llama.cpp.
- **`LLAMA_EXTRA_ARGS=--parallel 1`:** one slot instead of four, for a single user.

## Cost

| | Price |
|---|---|
| RTX Pro 6000 | ~$1.69-2.69 per hour ($2.69 on Secure Cloud in the first test) |
| Volume disk, pod running | $0.10/GB/month. 400 GB = $40/month, about $0.05 per hour |
| Volume disk, pod stopped | $0.20/GB/month. 400 GB = **$80/month, about $2.67 per day** |

GPU time also runs while the model downloads (335 GB):

| Average speed | Duration | GPU cost |
|---|---|---|
| **965 MB/s (measured)** | **6 min** | **$0.27** |
| 100 MB/s | 56 min | $1.57-1.94 |
| 200 MB/s | 28 min | $0.79-0.97 |
| 500 MB/s | 11 min | $0.31-0.39 |

**Stop or terminate?** A stopped pod costs more per day than one download. At the measured
965 MB/s, the download plus loading takes ~12 minutes and costs ~$0.55:

- **Terminate** if you won't use the pod again the same day. The next pod downloads again.
  Nothing on `/workspace` is kept.
- **Stop** only for short breaks, when 12 minutes of waiting matter more than ~$0.55. That equals
  about 5 hours of stopped storage.
- A stopped pod releases its GPU. If someone else rents it, the pod can only start without a GPU
  until one is free on that host, and you still pay for the disk.

Check the average MB/s in the pod log after the first boot and compare again. Also watch your
balance: RunPod terminates pods without a network volume when it reaches $0.

### Cost per result

Measured cost of the tests above, at the pod's total price per hour (GPU plus disk). GPU time is
the only cost that scales with use; the download and model load come on top once per pod.

| Setup | $/hr | Pelican, thinking off | Output tokens, pelican decode | Output tokens, short prompts | Download + load (once) |
|---|---|---|---|---|---|
| 1 GPU, ncmoe 24 | $2.75 | 255 s, **$0.19** | $30.0 per million | $28.3 per million | about 12 min, $0.55 |
| 2 GPUs, ncmoe 4 | $5.44 | 118 s, $0.18 | $27.3 per million | $25.6 per million | 23 min, $2.10 (at 240 MB/s) |
| **2 GPUs + DSpark** | $5.44 | 69 s, **$0.10** | **$17.8 per million** | **$23.0 per million** | 23 min, $2.10 (at 254 MB/s) |
| Q4_K_XL, 3 GPUs + DSpark | $8.14 | 66 s, $0.15 | $25.9 per million | $33.5 per million | 3-6 min, $0.40-0.75 |
| Q8_K_XL, 4 GPUs, all in VRAM, no drafter | $10.83 | 156 s, $0.47 | $62.5 per million | $61.5 per million | about 10 min, $1.80 |
| Q4_K_XL, 3 GPUs, effort 75 | $8.14 | 240 s, $0.54 | $32.6 per million | | |
| Q4_K_XL, 3 GPUs, effort 100 | $8.14 | 844 s avg, **$1.91** (best run: 1,070 s, $2.42) | $38.2 per million | | |

- **Cheapest per token: 2 GPUs + DSpark, UD-Q2_K_XL, thinking off.** 20-40% cheaper per token than
  one GPU, depending on the text, and 3.7 times as fast for the pelican.
- **The 2-GPU + DSpark pod is 3.5 times cheaper per token than the all-in-VRAM reference**
  (UD-Q8_K_XL on 4 GPUs: $62.5 vs $17.8 per million pelican tokens), and 1.8 times as fast.
- **Q4_K_XL on 3 GPUs** costs about 45% more per token for the SVG and about the same speed. It is
  closer to the original weights (KL divergence 0.009 vs 0.138 for Q2). Our tests (GSM8K 20/20 on
  both, pelicans) showed no clear quality difference; harder tasks may.
- **Thinking costs more per answer than per token:** effort 100 writes 8 times as many tokens, so
  one pelican costs about $2 instead of $0.10-0.15. Use it per request, not as a default.
- Download speed varies a lot between machines (240-3,136 MB/s), so the once-per-pod cost ranges
  from a few minutes to almost half an hour of GPU time. Check the average MB/s in the pod log.

### Owning vs renting (indicative)

Is it cheaper to buy a server like the 2-GPU pod? A rough calculation, not a quote. Prices are list
prices from the configurator at [primeline-solutions.com](https://www.primeline-solutions.com/)
(December 2026), net of VAT. **We did not negotiate and did not compare other shops**; both can
lower the price.

Server: Gigabyte G294-Z41 with 2× AMD EPYC 9335 (32 cores each), 2× RTX PRO 6000 Blackwell
Server Edition, 1.92 TB NVMe, 36 months parts replacement.

| Item | Net price |
|---|---|
| Server with 512 GB RAM (4× 128 GB) | €67,698 |
| RAM upgrade to 768 GB (12× 64 GB), see note below | +€11,600 |
| Network (10 GbE adapter, switch) and UPS, our guess | +€2,000 |
| **Total** | **€81,298** |

**RAM layout matters.** 4 modules on two sockets use only 4 of 24 memory channels. With
`LLAMA_N_CPU_MOE=6`, some expert weights are read from RAM for every token, so low bandwidth slows
decoding (by our estimate up to about a quarter). 12 modules triple the bandwidth and leave room
for UD-Q4_K_XL with the Q6_K Engram table (459 GB). 24 modules (+€44,000) are not worth it.

Assumptions:

- Electricity €0.28/kWh (business tariff in Germany). The server draws about 1.0 kW during
  inference and 0.3 kW idle, our estimate, not measured.
- Written off evenly over 3 years (the warranty) or 5 years. No resale value, financing or taxes.
- 1 € = $1.10.
- **Not included:** server room or colocation, air conditioning (adds roughly 30-50% to the
  electricity), maintenance and admin time. The server is too loud for an office.

| | 3 years | 5 years |
|---|---|---|
| Hardware per hour, running 24/7 | €3.09 | €1.86 |
| Electricity under load | €0.28 | €0.28 |
| **Total per hour at 24/7 use** | **€3.37 = $3.71** | **€2.14 = $2.35** |
| RunPod 2-GPU pod, Secure Cloud | $5.44 | $5.44 |
| **Break-even: use per day** | **about 16 h (67%)** | **about 10 h (41%)** |

The break-even assumes the server stays on and idles when unused; RunPod bills only while the pod
runs. Below 10-16 hours of real use per day, renting is cheaper. For test sessions like ours (a few
hours a week, $5-20 each) it is far cheaper. On Community Cloud (2× $1.69 instead of 2× $2.69) the
break-even rises further. Owning pays off for constant load, or when data must not leave the
building.

## Updating llama.cpp

Change the image tag in the template. Not every llama.cpp build has an image; the available tags are
listed [on GitHub](https://github.com/ggml-org/llama.cpp/pkgs/container/llama.cpp).

- `deepseek41` needs b11870 or newer. b13145 made prompt processing 2-3x faster for this model.
- Use the `server-cuda-*` tags (CUDA 12.8). CUDA 13.2.0 and 13.2.1 break IQ quants on Blackwell
  cards ([#28581](https://github.com/ggml-org/llama.cpp/issues/28581)).

## Troubleshooting

- **Garbage output:** there is an open llama.cpp report
  ([#32367](https://github.com/ggml-org/llama.cpp/issues/32367)) for another quant of this model on a
  Blackwell card, built with CUDA 13.2. `LLAMA_EXTRA_ARGS=--no-op-offload` fixed it there, at the
  cost of slower prompts.
- **Wrong words after reusing a cached prompt:** reported as fixed before the pinned version
  ([#30944](https://github.com/ggml-org/llama.cpp/issues/30944)). If it happens anyway, try
  `LLAMA_EXTRA_ARGS=--cache-ram 0`.
- **`reasoning_effort: "medium"` in a request:** the pinned version may apply 75 instead of 62
  ([#33690](https://github.com/ggml-org/llama.cpp/issues/33690)).

## License

[MIT](LICENSE) for the scripts, the template and the documentation in this repo.

- [prompts/pelican.txt](prompts/pelican.txt) is the prompt published by
  [Axel Labs](https://axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090), copied unchanged
  so the results are comparable. It is not covered by this license.
- The SVGs in [docs/](docs/) and [results/](results/) were generated by the models named next to
  them (DeepSeek-V4.1-Flash GGUFs, Claude models for the references).
- No model weights are included. `start.sh` downloads them at runtime; they are under their own
  licenses (see the DeepSeek [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and
  [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and the Unsloth
  [1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) and
  [1017](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) model pages, MIT).
