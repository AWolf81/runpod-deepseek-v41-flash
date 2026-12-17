#!/usr/bin/env bash
# start.sh: runs inside the official llama.cpp CUDA image on a RunPod Pod.
# Downloads the GGUF once to the local pod volume, then runs llama-server.
#
# All settings come from the environment variables of the RunPod template. See README.md.
# Keep DS_MODEL_ROOT on the pod's LOCAL volume disk (/workspace), not a network volume:
# the Engram table (135 GB for UD-Q2_K_XL) is mmap'd and read from disk during generation.
set -euo pipefail

export DS_REPO="${DS_REPO:-unsloth/DeepSeek-V4.1-Flash-1214-GGUF}"  # 1017: unsloth/DeepSeek-V4.1-Flash-1017-GGUF
export DS_QUANT="${DS_QUANT:-UD-Q2_K_XL}"
export DS_MODEL_ROOT="${DS_MODEL_ROOT:-/workspace/models}"
export DS_DRAFT="${DS_DRAFT:-}"   # DSpark drafter for speculative decoding: Q8_0, BF16 or empty (off)
# Separate Engram table instead of the one in the quant: Q6_K, Q5_K, IQ4_NL or empty (the quant's own).
# Needed for UD-Q3_K_XL, UD-Q4_K_XL and UD-Q8_K_XL, whose MXFP8 table mainline llama.cpp misreads.
export DS_ENGRAM="${DS_ENGRAM:-}"
LLAMA_N_CPU_MOE="${LLAMA_N_CPU_MOE:-28}"
case "${DS_ENGRAM}" in
    ""|Q6_K|Q5_K|IQ4_NL) ;;
    *) echo "[start] ERROR: DS_ENGRAM must be Q6_K, Q5_K or IQ4_NL (MXFP8 gives wrong output in mainline llama.cpp)"; exit 1 ;;
esac
LLAMA_CTX_SIZE="${LLAMA_CTX_SIZE:-65536}"
LLAMA_LOAD_MODE="${LLAMA_LOAD_MODE:-mmap}"
LLAMA_REASONING_EFFORT="${LLAMA_REASONING_EFFORT:-75}"
GPU_PRICE_PER_HR="${GPU_PRICE_PER_HR:-2.69}"
MODEL_DIR="${DS_MODEL_ROOT}/${DS_QUANT}"

log() { echo "[start] $(date -u +%FT%TZ) $*"; }
die() { log "ERROR: $*"; exit 1; }

install() {
    apt-get update -qq &&
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends "$@" >/dev/null
}

# ---------- 1) Optional SSH (RunPod sets PUBLIC_KEY from your account's SSH keys) ----------
start_sshd() {
    { command -v sshd >/dev/null || install openssh-server; } &&
    mkdir -p /root/.ssh /run/sshd &&
    chmod 700 /root/.ssh &&
    printf '%s\n' "${PUBLIC_KEY}" > /root/.ssh/authorized_keys &&
    chmod 600 /root/.ssh/authorized_keys &&
    ssh-keygen -A >/dev/null &&
    /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no \
                   -o PermitRootLogin=prohibit-password
}
if [[ -n "${PUBLIC_KEY:-}" ]]; then
    # An SSH problem should not take the API down
    if start_sshd; then log "sshd started on port 22"; else log "WARNING: sshd failed to start"; fi
fi

# ---------- 2) Check settings before paying for a 335 GB download ----------
# Require a key, because the RunPod proxy URL is public. llama-server reads it from the
# environment, so it does not show up in the process list.
[[ -n "${LLAMA_API_KEY:-}" ]] || die "set LLAMA_API_KEY"
export LLAMA_API_KEY

# Prints the first shard, but only if every shard of the set is there.
find_model() {
    local first total prefix i shard
    first="$(find "${MODEL_DIR}" -maxdepth 1 -name '*-00001-of-*.gguf' 2>/dev/null | sort | head -n1)"
    [[ -n "${first}" ]] || return 1
    total="${first##*-of-}"; total="${total%.gguf}"
    prefix="${first%-00001-of-*}"
    for ((i = 1; i <= 10#${total}; i++)); do
        shard="$(printf '%s-%05d-of-%s.gguf' "${prefix}" "${i}" "${total}")"
        # With DS_ENGRAM, the quant's own Engram shard is not downloaded (listed by fetch)
        if [[ -n "${DS_ENGRAM}" ]] && grep -qxF "${shard##*/}" "${MODEL_DIR}/.skip_shards" 2>/dev/null; then
            continue
        fi
        [[ -f "${shard}" ]] || return 1
    done
    echo "${first}"
}

# ---------- 3) Download (resumes partial downloads) ----------
disk_bytes() { { du -s -B1 "${DS_MODEL_ROOT}" 2>/dev/null || true; } | cut -f1; }

# rate <bytes> <seconds> -> "12.3 GB in 45 s, avg 273 MB/s"
rate() {
    awk -v b="$1" -v s="$2" 'BEGIN { if (s < 1) s = 1
        printf "%.1f GB in %d s, avg %.0f MB/s", b / 1e9, s, b / 1e6 / s }'
}

progress() {
    while sleep 60; do
        log "downloading: $(rate $(($(disk_bytes) - $1)) $(($(date +%s) - $2)))"
    done
}

# Files end up in MODEL_DIR and appear there only when complete.
# Exit code 2: a retry cannot help (wrong quant name, disk too small).
fetch() {
    HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1 python3 - <<'PY'
import os
import shutil
import sys

from huggingface_hub import HfApi, snapshot_download


def fail(msg):
    print(f"[start] ERROR: {msg}", flush=True)
    sys.exit(2)


repo, quant, root, draft, engram = (os.environ[k] for k in ("DS_REPO", "DS_QUANT", "DS_MODEL_ROOT", "DS_DRAFT", "DS_ENGRAM"))
info = HfApi().model_info(repo, files_metadata=True)
files = [f for f in info.siblings if f.rfilename.startswith(quant + "/")]
if not files:
    folders = {f.rfilename.split("/")[0] for f in info.siblings if "/" in f.rfilename and f.rfilename.endswith(".gguf")}
    fail(f"no folder {quant} in {repo}. Available: {', '.join(sorted(folders))}")
patterns = [f"{quant}/*"]
if engram:
    tables = [f for f in info.siblings if f.rfilename.startswith("engram/") and "-engram-" in f.rfilename]
    match = [f for f in tables if f.rfilename.endswith(f"-engram-{engram}.gguf_file")]
    if not match:
        fail(f"no Engram table {engram} in {repo}. Available: {', '.join(sorted(os.path.basename(f.rfilename) for f in tables))}")
    # The quant's own table is the shard with the size of one of the separate tables (> 50 GB)
    sizes = [f.size for f in tables]
    own = [f for f in files if f.size > 50e9 and any(abs(f.size - z) < 0.01 * z for z in sizes)]
    if len(own) != 1:
        fail(f"cannot tell which shard of {quant} holds the Engram table")
    files = [f for f in files if f is not own[0]] + match[:1]
    patterns = [f.rfilename for f in files if f.rfilename.startswith(quant + "/")] + [match[0].rfilename]
    os.makedirs(os.path.join(root, quant), exist_ok=True)
    with open(os.path.join(root, quant, ".skip_shards"), "w") as h:
        h.write(os.path.basename(own[0].rfilename) + "\n")
    print(f"[start] Engram table {engram} instead of {os.path.basename(own[0].rfilename)} "
          f"({own[0].size / 1e9:.1f} GB not downloaded)", flush=True)
if draft:
    drafts = [f for f in info.siblings if os.path.basename(f.rfilename).startswith("dspark-")]
    match = [f for f in drafts if f.rfilename.endswith(f"-{draft}.gguf")]
    if not match:
        names = sorted(os.path.basename(f.rfilename) for f in drafts)
        fail(f"no DSpark drafter for DS_DRAFT={draft} in {repo}. Available: {', '.join(names) or 'none'}")
    files += match[:1]
    patterns.append(match[0].rfilename)

# Allocated blocks already on disk for this quant, including partial files
have = 0
for base in (quant, f".cache/huggingface/download/{quant}", "engram", ".cache/huggingface/download/engram"):
    for folder, _, names in os.walk(os.path.join(root, base)):
        have += sum(os.stat(os.path.join(folder, n)).st_blocks * 512 for n in names)

total = sum(f.size for f in files)
need = max(total - have, 0)
free = shutil.disk_usage(root).free
print(f"[start] {repo}/{quant}: {total / 1e9:.1f} GB, {need / 1e9:.1f} GB to go, {free / 1e9:.1f} GB free", flush=True)
if need > free:
    fail("not enough disk space. Use a bigger volume disk or delete other quants.")

snapshot_download(repo, revision=info.sha, allow_patterns=patterns, local_dir=root)
PY
}

download() {
    local start_bytes start_s secs pid attempt rc=1
    if ! python3 -c 'import huggingface_hub' 2>/dev/null; then
        log "installing huggingface_hub"
        install python3-pip ca-certificates || die "apt-get failed"
        pip3 install -q --no-cache-dir --break-system-packages --root-user-action=ignore \
            "huggingface_hub==2.7.0" || die "pip failed"
    fi
    mkdir -p "${DS_MODEL_ROOT}"
    start_bytes="$(disk_bytes)"; start_s="$(date +%s)"
    log "download start: ${DS_REPO} ${DS_QUANT} -> ${MODEL_DIR}"
    progress "${start_bytes}" "${start_s}" & pid=$!
    for attempt in 1 2 3 4 5; do
        rc=0; fetch || rc=$?
        [[ "${rc}" == 0 || "${rc}" == 2 ]] && break
        log "download attempt ${attempt} of 5 failed (exit ${rc})"
        [[ "${attempt}" == 5 ]] || sleep 15
    done
    kill "${pid}" 2>/dev/null || true
    secs=$(($(date +%s) - start_s))
    log "download end: $(rate $(($(disk_bytes) - start_bytes)) "${secs}")"
    log "GPU cost of the download: $(awk -v s="${secs}" -v p="${GPU_PRICE_PER_HR}" \
        'BEGIN { printf "~$%.2f at $%.2f/hr (GPU_PRICE_PER_HR)", s / 3600 * p, p }')"
    [[ "${rc}" == 0 ]] || die "download failed"
}

# Prints the DSpark drafter file if DS_DRAFT is set and it is on disk.
find_draft() {
    find "${DS_MODEL_ROOT}" -maxdepth 2 -name "dspark-*-${DS_DRAFT}.gguf" 2>/dev/null | sort | head -n1 | grep .
}

# Prints the separate Engram table if DS_ENGRAM is set and it is on disk.
find_engram() {
    find "${DS_MODEL_ROOT}/engram" -maxdepth 1 -name "*-engram-${DS_ENGRAM}.gguf_file" 2>/dev/null | sort | head -n1 | grep .
}

if [[ "${DS_FORCE_DOWNLOAD:-0}" == "1" ]] || ! find_model >/dev/null ||
   { [[ -n "${DS_DRAFT}" ]] && ! find_draft >/dev/null; } ||
   { [[ -n "${DS_ENGRAM}" ]] && ! find_engram >/dev/null; }; then
    download
else
    log "model already on disk, skipping download"
fi
MODEL="$(find_model)" || die "incomplete shard set in ${MODEL_DIR}"
log "model: ${MODEL}"

# --ple loads the separate Engram table; llama.cpp then ignores the quant's missing table shard.
ENGRAM_ARGS=()
if [[ -n "${DS_ENGRAM}" ]]; then
    ENGRAM="$(find_engram)" || die "Engram table ${DS_ENGRAM} not found under ${DS_MODEL_ROOT}/engram"
    log "engram: ${ENGRAM}"
    ENGRAM_ARGS=(--ple "${ENGRAM}")
fi

# Speculative decoding with the DSpark block drafter (~8 GB on the GPU). The drafter borrows
# the target's embeddings and output head, so it has to span the same GPUs as the target.
DRAFT_ARGS=()
if [[ -n "${DS_DRAFT}" ]]; then
    DRAFT="$(find_draft)" || die "DSpark drafter ${DS_DRAFT} not found under ${DS_MODEL_ROOT}"
    log "draft: ${DRAFT} (n-max ${LLAMA_DRAFT_N_MAX:-3})"
    DRAFT_ARGS=(--model-draft "${DRAFT}" --spec-type draft-dspark
                --spec-draft-n-max "${LLAMA_DRAFT_N_MAX:-3}" --gpu-layers-draft all)
fi

# ---------- 4) Serve ----------
# nproc can report all cores of the host instead of the pod's share, and too many threads
# make CPU experts much slower. Order: LLAMA_THREADS, RunPod's vCPU count, cgroup limit, nproc.
cpu_count() {
    local quota period
    if [[ "${RUNPOD_CPU_COUNT:-}" =~ ^[1-9][0-9]*$ ]]; then echo "${RUNPOD_CPU_COUNT}"; return; fi
    if read -r quota period 2>/dev/null < /sys/fs/cgroup/cpu.max && [[ "${quota}" != max ]]; then
        echo $(((quota + period - 1) / period)); return
    fi
    nproc
}
THREADS="${LLAMA_THREADS:-$(cpu_count)}"

read -r -a EXTRA_ARGS <<< "${LLAMA_EXTRA_ARGS:-}"

log "starting llama-server: n-cpu-moe=${LLAMA_N_CPU_MOE} ctx=${LLAMA_CTX_SIZE} threads=${THREADS} load-mode=${LLAMA_LOAD_MODE} draft=${DS_DRAFT:-off} engram=${DS_ENGRAM:-own} extra=${LLAMA_EXTRA_ARGS:-none}"

#   --n-cpu-moe N     routed experts of the first N of 40 layers stay in system RAM (see README)
#   --fit off         the split is set by hand here; --fit would only log that it gives up
#   --lazy-mode on    read Engram rows from disk on demand. The table is one tensor,
#                     per_layer_token_embd.weight, and it stays mmap'd in every --load-mode
#   --override-tensor keeps that table off the GPU even if someone turns lazy mode off
exec /app/llama-server \
    --model "${MODEL}" \
    "${ENGRAM_ARGS[@]}" \
    --alias "${SERVED_MODEL_NAME:-deepseek-v4.1-flash}" \
    --host 0.0.0.0 --port "${LLAMA_PORT:-8000}" \
    --n-gpu-layers all \
    --n-cpu-moe "${LLAMA_N_CPU_MOE}" \
    --override-tensor "per_layer_token_embd.weight=CPU" \
    --fit off \
    --load-mode "${LLAMA_LOAD_MODE}" --lazy-mode on \
    --ctx-size "${LLAMA_CTX_SIZE}" \
    --flash-attn on \
    --threads "${THREADS}" \
    --jinja \
    --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
    --chat-template-kwargs "{\"reasoning_effort\":${LLAMA_REASONING_EFFORT}}" \
    "${DRAFT_ARGS[@]}" \
    "${EXTRA_ARGS[@]}"
