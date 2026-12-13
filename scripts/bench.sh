#!/usr/bin/env bash
# bench.sh: prompt and decode speed of a running llama-server endpoint.
#
#   BASE_URL=https://<pod-id>-8000.proxy.runpod.net LLAMA_API_KEY=... scripts/bench.sh
#
# Optional: PROMPT_TOKENS="512 4096" (approximate sizes), GEN_TOKENS=128, RUNS=2
# Needs curl and jq. The tok/s figures are llama-server's own timings, so network latency is
# not included. Requests are streamed, because the RunPod proxy cuts silent ones at 100 s.
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
BASE_URL="${BASE_URL%/}"; BASE_URL="${BASE_URL%/v1}"
: "${LLAMA_API_KEY:?set LLAMA_API_KEY}"
GEN_TOKENS="${GEN_TOKENS:-128}"
RUNS="${RUNS:-2}"
read -r -a SIZES <<< "${PROMPT_TOKENS:-512 4096}"

for cmd in curl jq; do
    command -v "${cmd}" >/dev/null || { echo "bench.sh needs ${cmd}" >&2; exit 1; }
done

tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT

# Passed as a file, so the key does not show up in the process list
printf 'Authorization: Bearer %s\n' "${LLAMA_API_KEY}" > "${tmp}/auth"

# make_prompt <tokens> <seed>: random words, so no run can reuse another run's prefix
make_prompt() {
    awk -v n="$1" -v seed="$2" 'BEGIN {
        count = split("river market engine garden copper signal winter planet library harbor method " \
                      "window silver forest theory bridge number system valley record camera island", w, " ")
        srand(seed)
        for (i = 0; i < n - 20; i++) printf "%s ", w[int(rand() * count) + 1]
        print "\nWrite a long story that uses these words."
    }'
}

# run <prompt tokens> <max tokens> -> "prompt_n prompt_tok/s gen_n decode_tok/s"
run() {
    local http
    make_prompt "$1" "${RANDOM}${RANDOM}" > "${tmp}/prompt"
    jq -n --rawfile p "${tmp}/prompt" --argjson n "$2" '{
        messages: [{role: "user", content: $p}], max_tokens: $n,
        stream: true, cache_prompt: false, ignore_eos: true
    }' > "${tmp}/body"
    http="$(curl -sS -N -o "${tmp}/out" -w '%{http_code}' "${BASE_URL}/v1/chat/completions" \
        -H "@${tmp}/auth" -H 'Content-Type: application/json' --data-binary "@${tmp}/body")"
    if [[ "${http}" != 200 ]]; then
        echo "HTTP ${http}: $(head -c 500 "${tmp}/out")" >&2
        return 1
    fi
    sed -n 's/^data: \({.*\)/\1/p' "${tmp}/out" | jq -rs '
        (map(.timings // empty) | last) as $t
        | if $t == null then error("no timings in the response: \(last)") else
          [$t.prompt_n, $t.prompt_per_second, $t.predicted_n, $t.predicted_per_second] | @tsv end'
}

echo "endpoint: ${BASE_URL}"
echo "warm-up..."
run 64 16 >/dev/null

printf '%-5s %14s %14s %12s %14s\n' run prompt_tokens prompt_tok/s gen_tokens decode_tok/s
for size in "${SIZES[@]}"; do
    for ((r = 1; r <= RUNS; r++)); do
        line="$(run "${size}" "${GEN_TOKENS}")"
        read -r pn pt gn gt <<< "${line}"
        LC_ALL=C printf '%-5s %14d %14.1f %12d %14.1f\n' "${r}" "${pn}" "${pt}" "${gn}" "${gt}"
    done
done
