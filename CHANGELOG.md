# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-23

### Added

- Optional DeepSeek Harness (`dsh`) agent on the pod: set `DSH_VERSION` (tested `0.3.0-rc.4`).
  `start.sh` installs Node.js (SHA-256 checked) and `dsh` on the volume disk, points it at
  llama-server (provider `runpod`, key from `LLAMA_API_KEY`, context read from `/props`) and starts
  its web UI on port 3080 once the model is loaded. Runs in the background; llama-server is
  unaffected if it fails.
- `DSH_BIND`: `local` (default, `127.0.0.1`, reach it over an SSH tunnel) or `proxy` (RunPod proxy
  URL, token login). Also `DSH_PORT`, `DSH_NODE_VERSION`, `DSH_WORKDIR`.
- `DSH_SKILLS=strix`: the nine Strix security-testing skills (usestrix/strix, pinned by
  `STRIX_REF`). They drive the `strix` CLI, which needs Docker or a Strix Cloud account.
- SSH logins get `dsh`, `DSH_HOME` and `LLAMA_API_KEY` (`/etc/profile.d/dsh.sh`, root only), so
  `dsh --profile headless "task"` works in a terminal.
- Thinking in dsh: off by default (`thinking_mode: chat`), `high` in the model picker turns it on.
- README: "Agents" section, DeepSeek Harness on the pod and opencode on your computer.
- Template: HTTP port 3080 (`dsh`).

### Tested

- In the `server-cuda-b13186` image with a stand-in for llama-server: install, reuse on the next
  boot, provider and key, headless run from a login shell, both bind modes, profile files left
  alone after a change, Strix skills loaded. Not yet tested with the real model on a GPU pod.

## [0.2.1] - 2026-12-19

### Changed

- Template: prompts are read 2.4× faster on 2 GPUs (627 → 1,531 tok/s at 64K) with the same
  decode speed: `LLAMA_LOAD_MODE=none` (pinned RAM) and `-b 2048 -ub 1024` in `LLAMA_EXTRA_ARGS`.
  `start.sh` is unchanged; only the template variables changed.

### Added

- `prefill` test in `scripts/axel_suite.py`: prompt processing at 8K, 32K and 64K tokens.
- Prompt processing results for ubatch 512-8192, mmap and pinned RAM, and their decode cost
  (README, `results/prefill-tuning`).
- Template README: setting for long prompts (`-ub 4096`, about 2,200 tok/s).

### Fixed

- Template: `LLAMA_CTX_SIZE=262144` was missing, so new pods started with 64K context.

## [0.2.0] - 2026-12-17

### Changed

- Default model is now DeepSeek-V4.1-Flash-1214 (`DS_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF`).
  1017 stays available by setting `DS_REPO=unsloth/DeepSeek-V4.1-Flash-1017-GGUF`.

### Added

- `tools` test in `scripts/axel_suite.py`: OpenAI tool calling, including parallel calls and a
  round trip, with thinking off and on.
- 1214 results on 2 GPUs + DSpark: pelican ×4, short prompts, needle, tool calls.
- `DS_REPO` in the environment variable table and `.env.example`.
- Link to the public RunPod template.
- Pelican video: 2 GPUs with thinking off next to thinking effort 100.

### Tested

- 1214 on the template defaults (2× RTX PRO 6000): pelican 80.4 tok/s (4/4 complete), short
  prompts 65.4 tok/s, needle 60K 3/3, tool calls 10/10 with llama.cpp b13186.
- 1214 pelican with thinking effort 100: 68,205 tokens, 20.5 min, 55.4 tok/s, complete SVG.

## [0.1.1] - 2026-12-14

### Added

- REST API deploy example with `minRAMPerGPU` (RunPod assigns RAM per GPU; the deploy page and
  `runpodctl` cannot filter on it).
- Notes on llama-server's web UI and on `LLAMA_ARG_*` variables.

### Changed

- Template defaults are now the recommended 2-GPU + DSpark setup (`DS_DRAFT=Q8_0`,
  `LLAMA_N_CPU_MOE=6`, `LLAMA_EXTRA_ARGS=--tensor-split 55,45`). The template README starts with
  the 1-GPU and 2-GPU settings side by side.
- The template no longer sets `HF_TOKEN` (it referenced a secret), so deploying does not fail
  without that secret. Add it per pod if you have one.
- Minimum vRAM in the template's GPU compatibility: 96 GB.
- Template context: `LLAMA_CTX_SIZE=262144` on 2 GPUs (tested up to a 256,761-token prompt,
  3/3 found, about 4.7 GB VRAM free per card), `131072` for 1 GPU. The `start.sh` default stays
  65536.
- Template start command pinned to a release tag instead of `main`.

### Tested

- The unchanged v0.1.0 template on a fresh 2-GPU pod: 88.3 tok/s pelican, API key enforced, web
  UI served, and needles at 8K, 100K and 256K context, see "Long context" in the README.

## [0.1.0] - 2026-12-13

First release. Experimental: every setup was measured on one pod.

### Added

- RunPod template that runs DeepSeek-V4.1-Flash (Unsloth GGUF) with llama.cpp's `llama-server`
  (official image `server-cuda-b13186`) and an OpenAI-compatible API on port 8000. No custom
  Docker image: the start command fetches `start.sh` from this repo.
- `start.sh`: downloads the selected quant to the volume (`DS_QUANT`, default UD-Q2_K_XL), logs
  download speed and its GPU cost, and starts `llama-server` with experts split between GPU and
  system RAM (`LLAMA_N_CPU_MOE`).
- `DS_DRAFT`: optional DSpark speculative decoding with the Q8_0 or BF16 drafter.
- `DS_ENGRAM`: swaps the quant's MXFP8 Engram table, which mainline llama.cpp reads wrongly, for
  Q6_K, Q5_K or IQ4_NL from the repo's `engram/` folder.
- `scripts/axel_suite.py`: the Axel Labs tests (pelican SVG, 18 short prompts, needle in a long
  log), with `--effort` for thinking and `--repeat` for several pelican runs.
- `scripts/eval.py` (GSM8K) and `scripts/bench.sh` (prompt and decode speed).
- `runpod-template.md`: the template README, plus template setup in the README.
- Results for UD-Q2_K_XL on 1 and 2 RTX PRO 6000 (with and without DSpark), UD-Q4_K_XL on 3 with
  DSpark (thinking off and on), and UD-Q8_K_XL on 4 with everything in VRAM.
- Reference pelicans from Claude Opus, Sonnet, Fable and Haiku, and a frame-by-frame animation
  check against Axel Labs' result.
- Cost per result, and an indicative owning vs renting comparison.
- MIT license.

[Unreleased]: https://github.com/AWolf81/runpod-deepseek-v41-flash/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/AWolf81/runpod-deepseek-v41-flash/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/AWolf81/runpod-deepseek-v41-flash/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/AWolf81/runpod-deepseek-v41-flash/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/AWolf81/runpod-deepseek-v41-flash/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/AWolf81/runpod-deepseek-v41-flash/releases/tag/v0.1.0
