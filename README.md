# DeepSeek-V4.1-Flash on a RunPod Pod (llama.cpp)

Run the 748B-parameter DeepSeek-V4.1-Flash on one rented RTX Pro 6000 and use it through an
OpenAI-compatible API. There is no Docker image to build: the RunPod template uses the official
llama.cpp image and runs [start.sh](start.sh) from this repo. You set the options as environment
variables when you create the pod.

> [!WARNING]
> **Experimental, not tested on RunPod yet.** The scripts have only been checked locally: on CPU
> with the real model headers and a tiny test model. Nobody has run the full download, GPU
> inference or the memory split on an RTX Pro 6000 yet. Expect to adjust `LLAMA_N_CPU_MOE` and
> other settings, and please open an issue with your results.

The model is split three ways:

| Part ([UD-Q2_K_XL](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)) | Size | Where it lives |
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
| CPU | full EPYC 9534 socket | 16 vCPUs |
| Decode | 79 tok/s in one showcase run, 43 tok/s over 18 short prompts | not measured yet |

## Setup

### 1. Create the template (once)

RunPod → Templates → New Template:

| Setting | Value |
|---|---|
| Container image | `ghcr.io/ggml-org/llama.cpp:server-cuda-b13186` |
| Container start command | see below |
| Container disk | 20 GB |
| Volume disk | **400 GB**, mounted at `/workspace` |
| Expose HTTP ports | `8000`, label `api` |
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
  --name deepseek-v41-flash \
  --image ghcr.io/ggml-org/llama.cpp:server-cuda-b13186 \
  --container-disk-in-gb 20 --volume-in-gb 400 --volume-mount-path /workspace \
  --ports "8000/http,22/tcp" --port-labels "8000=api,22=ssh" \
  --env '{"LLAMA_API_KEY":"{{ RUNPOD_SECRET_LLAMA_API_KEY }}","HF_TOKEN":"{{ RUNPOD_SECRET_HF_TOKEN }}","LLAMA_N_CPU_MOE":"28"}' \
  --docker-entrypoint "bash,-c" \
  --docker-start-cmd "curl -fsSL https://raw.githubusercontent.com/AWolf81/runpod-deepseek-v41-flash/main/start.sh -o /start.sh && exec bash /start.sh" \
  --readme "$(cat runpod-template.md)"
```

Run it from the repo root: [runpod-template.md](runpod-template.md) is the README shown in RunPod
when someone picks the template. To refresh it on an existing template:
`runpodctl template update <template-id> --readme "$(cat runpod-template.md)"`.

GPU compatibility (including the allowed CUDA versions) cannot be set with `runpodctl template`;
set it in the web console (Templates → Edit →
GPU Compatibility):

- **Recommended GPUs:** RTX PRO 6000.
- **Advanced compatibility settings:**
  - Allowed CUDA versions: 12.8 and newer only (the image needs a 12.8+ driver).
  - Minimum vRAM: 80 GB (the GPU part needs ~68 GiB at `LLAMA_N_CPU_MOE=28`). This already
    excludes smaller cards, so the incompatible list can stay empty. Use 96 to allow only
    RTX PRO 6000 class and larger.
  - Minimum RAM: 150 GB (~127 GB of experts live in system RAM at `LLAMA_N_CPU_MOE=28`).

`{{ RUNPOD_SECRET_LLAMA_API_KEY }}` reads a RunPod secret named `LLAMA_API_KEY` (Settings →
Secrets). Use an upper-case secret name: the template editor's secret picker did not find a
lower-case one. `HF_TOKEN` works the same way; drop it from `--env` if you have no such secret.
You can also type the key in when you create the pod.

Use the **volume disk**, not a network volume. Engram rows are read from disk during generation,
and the latency of a network volume would slow down decoding.

### 2. Create a pod

Pods → Deploy → **RTX Pro 6000** (96 GB VRAM, ~188 GB RAM, 16 vCPUs) → select the template →
**Edit Template** → set the environment variables for this pod. The host's driver has to support
CUDA 12.8 or newer.

Or with runpodctl. A template cannot store the minimum CUDA version for runpodctl, so pass it
here:

```bash
runpodctl pod create \
  --template-id <template-id> \
  --gpu-id "NVIDIA RTX PRO 6000 Blackwell Server Edition" \
  --min-cuda-version 12.8 \
  --name deepseek-v41-flash \
  --wait-for running
```

`--gpu-id "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"` is the other 96 GB variant.

The first boot downloads 335 GB and then loads the model. The pod log shows the progress once a
minute, and at the end:

```
[start] <time> download end: <GB> in <seconds>, avg <MB/s>
[start] <time> GPU cost of the download: ~$<cost> at $2.09/hr (GPU_PRICE_PER_HR)
```

### 3. Test it

`/health` answers 200 when the model is ready. Then:

```bash
export LLAMA_API_KEY=...
export BASE_URL=https://<pod-id>-8000.proxy.runpod.net

curl "$BASE_URL/v1/chat/completions" \
  -H "Authorization: Bearer $LLAMA_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"deepseek-v4.1-flash","stream":true,"messages":[{"role":"user","content":"Hi"}]}'
```

Any OpenAI-compatible client can use `$BASE_URL/v1`. **Turn streaming on:** the RunPod proxy closes
a request that has not answered after 100 seconds (HTTP 524), and a long non-streamed answer takes
longer than that.

### Environment variables

| Variable | Default | |
|---|---|---|
| `LLAMA_API_KEY` | none, **required** | The proxy URL is public. Create one with `openssl rand -hex 32` |
| `HF_TOKEN` | none | Only raises Hugging Face rate limits |
| `DS_QUANT` | `UD-Q2_K_XL` | Folder name in the GGUF repo, see [Quants](#quants) |
| `LLAMA_N_CPU_MOE` | `28` | See [Tuning](#tuning) |
| `LLAMA_CTX_SIZE` | `65536` | Shared by all parallel slots |
| `LLAMA_EXTRA_ARGS` | none | More llama-server flags, split on spaces |
| `LLAMA_THREADS` | the pod's vCPU count | |
| `LLAMA_LOAD_MODE` | `mmap` | |
| `LLAMA_REASONING_EFFORT` | `75` | 1-100. low = 50, medium = 62, high = 75, max = 100 |
| `GPU_PRICE_PER_HR` | `2.09` | Only used for the cost line in the log |
| `DS_FORCE_DOWNLOAD` | `0` | `1` checks the files against Hugging Face again |
| `PUBLIC_KEY` | set by RunPod | Starts SSH, see below |

[.env.example](.env.example) lists the common ones.

### SSH (optional)

RunPod sets `PUBLIC_KEY` from the SSH keys in your account. `start.sh` then installs and starts
`sshd` (key login only). Expose TCP port 22 and use the "SSH over exposed TCP" command from the
Connect tab. Each fresh container creates new host keys, so your client may report a changed host
key after a stop and start.

## Quants

| Unsloth quant | Download | RAM+VRAM needed | Fits an RTX Pro 6000 pod? |
|---|---|---|---|
| UD-IQ1_S   | 233 GB | 122 GB | yes |
| UD-Q2_K_XL | 335 GB | 200 GB | **yes (default)** |
| UD-IQ3_XXS | 395 GB | 234 GB | tight, try after Q2 works. Needs a ~450 GB volume |
| UD-Q3_K_XL and larger | 485+ GB | 282+ GB | no |

Don't use UD-Q3_K_XL, UD-Q4_K_XL or UD-Q8_K_XL on a bigger pod either: Unsloth warns that mainline
llama.cpp reads their MXFP8 Engram table wrongly and gives wrong output without an error.

## Benchmark

```bash
BASE_URL=https://<pod-id>-8000.proxy.runpod.net LLAMA_API_KEY=... scripts/bench.sh
```

It prints prompt and decode tok/s as measured by the server. `PROMPT_TOKENS="512 4096 16384"`,
`GEN_TOKENS` and `RUNS` change the workload. It needs `curl` and `jq`.

This setup has not been benchmarked yet. Measure it before relying on it for agent work.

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
| 24 | 106 GB | 87.1 GiB | probably the best value for this card |
| 23 | 101 GB | 91.6 GiB | very tight |
| 22 | 96 GB | 96.1 GiB | does not fit |

The card has about 95.6 GiB. The KV cache adds only about 0.9 GiB at 64K context. Compute buffers
come on top and have to be measured on the pod.

1. Boot with 28, send a long prompt, and read the used memory in `nvidia-smi`.
2. Lower N one step at a time (4.5-5.4 GB per layer) until 3-5 GiB are free. Change it under
   **Edit Pod**. The pod restarts, but the model stays on the volume disk.
3. Run `scripts/bench.sh` after each step. If loading fails with an out-of-memory error, raise N by 1.

### Other settings

- **`LLAMA_CTX_SIZE`:** `131072` should need only about 1 GiB more. Check the free VRAM afterwards.
- **`LLAMA_THREADS`:** vCPUs are usually hyperthreads. Try `8` against the default of 16.
- **`LLAMA_LOAD_MODE=none`:** loads the experts into pinned RAM instead of mapping the file. Uploads
  to the GPU are faster, which helps long prompts, and Engram reads cannot push experts out of the
  page cache. The Engram table itself stays on disk.
- **`LLAMA_EXTRA_ARGS=--moe-cache-mib 8192`:** keeps the most used RAM experts in a GPU cache. It
  competes with a lower N for the same VRAM, so benchmark both. See `docs/moe-cache.md` in llama.cpp.
- **`LLAMA_EXTRA_ARGS=--parallel 1`:** one slot instead of four, for a single user.

## Cost

| | Price |
|---|---|
| RTX Pro 6000 | ~$1.69-2.09 per hour |
| Volume disk, pod running | $0.10/GB/month. 400 GB = $40/month, about $0.05 per hour |
| Volume disk, pod stopped | $0.20/GB/month. 400 GB = **$80/month, about $2.67 per day** |

GPU time also runs while the model downloads (335 GB):

| Average speed | Duration | GPU cost |
|---|---|---|
| 100 MB/s | 56 min | $1.57-1.94 |
| 200 MB/s | 28 min | $0.79-0.97 |
| 500 MB/s | 11 min | $0.31-0.39 |

**Stop or terminate?** A stopped pod costs more per day than one download, even at 100 MB/s:

- **Terminate** if you won't use the pod again the same day. The next pod downloads again.
  Nothing on `/workspace` is kept.
- **Stop** for breaks of a few hours, when the waiting time matters more than about $1. At 200 MB/s,
  a download costs as much as 7-9 hours of stopped storage.
- A stopped pod releases its GPU. If someone else rents it, the pod can only start without a GPU
  until one is free on that host, and you still pay for the disk.

Check the average MB/s in the pod log after the first boot and compare again. Also watch your
balance: RunPod terminates pods without a network volume when it reaches $0.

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
