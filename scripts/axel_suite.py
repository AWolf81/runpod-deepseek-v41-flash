#!/usr/bin/env python3
"""Reproduce the Axel Labs DeepSeek-V4.1-Flash tests against llama-server.

Source: https://axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090
  pelican  Their exact prompt (prompts/pelican.txt, SHA-256 matches their proof packet),
           thinking off, no output cap. Saves the SVG and decode / end-to-end tok/s.
           Axel: 6,862 tokens, TTFT 4.50 s, 78.76 decode tok/s, 74.91 end-to-end.
  short    18 short prose + coding prompts, 256 output tokens each, pooled decode tok/s.
           Axel did not publish their prompts; prompts/short.json is our own set.
           Axel: 42.81 pooled decode tok/s.
  needle   Synthetic engineering log with three values hidden near the start, middle and
           end; the model must return them as JSON (thinking on). Axel used 127,993 tokens
           (needs LLAMA_CTX_SIZE=131072); the default here fits the 65536 default context.
           Axel: TTFT 196.90 s, 3/3 correct.
  tools    Not an Axel test. OpenAI tool calling: one call, two parallel calls of the same
           tool, two different tools at once, a round trip with tool results, and a prompt
           that needs no tool. Each case runs with thinking off and on (effort 50).
  prefill  Not an Axel test. Prompt processing speed at 8K, 32K and 64K tokens: a new log
           for each size, prompt cache off, thinking off, 8 output tokens.

Results go to results/<label>/ (summary.json, pelican.svg, ...). Standard library only.
  BASE_URL=https://<pod-id>-8000.proxy.runpod.net LLAMA_API_KEY=... \
    scripts/axel_suite.py --label UD-Q2_K_XL-ncmoe28 [pelican short needle]
  Pelican with thinking on, 3 runs (pelican-1.svg ... and pelican-N_reasoning.txt):
    scripts/axel_suite.py --label Q4-think75 --effort 75 --repeat 3 pelican
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UA = "llama-eval/1.0"  # RunPod's Cloudflare proxy rejects the default Python-urllib agent


def post(base, key, path, body):
    return urllib.request.Request(
        f"{base}{path}", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 "User-Agent": UA})


def chat(base, key, prompt, max_tokens=None, thinking=True, effort=None, extra=None):
    """Streamed chat; return content, reasoning, server timings and client-side timings."""
    kwargs = {"thinking_mode": "thinking" if thinking else "chat"}
    if effort is not None:
        kwargs["reasoning_effort"] = effort
    body = {"messages": [{"role": "user", "content": prompt}], "stream": True,
            "cache_prompt": False, "return_progress": True, "chat_template_kwargs": kwargs}
    if max_tokens:
        body["max_tokens"] = max_tokens
    body.update(extra or {})
    content, reasoning, timings, finish = [], [], {}, None
    t0 = time.time()
    t_first = None
    with urllib.request.urlopen(post(base, key, "/v1/chat/completions", body), timeout=7200) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            timings = ev.get("timings", timings)
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece and t_first is None:
                    t_first = time.time()
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or "")
                finish = ch.get("finish_reason") or finish
    t_end = time.time()
    n = timings.get("predicted_n", 0)
    return {
        "content": "".join(content), "reasoning": "".join(reasoning), "finish": finish,
        "timings": timings, "prompt_tokens": timings.get("prompt_n"), "output_tokens": n,
        "ttft_s": round((t_first or t_end) - t0, 2), "end_to_end_s": round(t_end - t0, 2),
        # same method as Axel: tokens after the first delivery / remaining decode seconds
        "client_decode_tok_s": round((n - 1) / (t_end - t_first), 2) if t_first and n > 1 and t_end > t_first else 0,
        "end_to_end_tok_s": round(n / (t_end - t0), 2) if n else 0,
        "server_decode_tok_s": round(timings.get("predicted_per_second", 0), 2),
        "server_prompt_tok_s": round(timings.get("prompt_per_second", 0), 2),
        # speculative decoding (DS_DRAFT): drafted tokens and how many the target accepted
        "draft_n": timings.get("draft_n", 0), "draft_accepted": timings.get("draft_n_accepted", 0),
    }


def pelican_once(base, key, out, effort=None, suffix=""):
    prompt = (ROOT / "prompts" / "pelican.txt").read_text()
    r = chat(base, key, prompt, thinking=effort is not None, effort=effort)
    text = r["content"]
    m = re.search(r"<svg.*</svg>", text, re.S)
    (out / f"pelican{suffix}.svg").write_text(m.group(0) if m else text)
    (out / f"pelican{suffix}_raw.txt").write_text(text)
    if r["reasoning"]:
        (out / f"pelican{suffix}_reasoning.txt").write_text(r["reasoning"])
    res = {k: v for k, v in r.items() if k not in ("content", "reasoning", "timings")}
    res["reasoning_chars"] = len(r["reasoning"])
    res["svg_complete"] = bool(m)
    res["draft_acceptance"] = round(r["draft_accepted"] / r["draft_n"], 3) if r["draft_n"] else None
    return res


def pelican(base, key, out, effort=None, repeat=1):
    """Pelican SVG. effort=None: thinking off (Axel). effort=1..100: thinking on.
    repeat>1 saves pelican-1.svg, pelican-2.svg, ... and averages the speeds."""
    if repeat == 1:
        res = pelican_once(base, key, out, effort)
    else:
        runs = []
        for i in range(1, repeat + 1):
            print(f"   run {i}/{repeat}", flush=True)
            runs.append(pelican_once(base, key, out, effort, f"-{i}"))
        avg = lambda k: round(sum(r[k] for r in runs) / len(runs), 2)
        res = {k: avg(k) for k in ("output_tokens", "ttft_s", "end_to_end_s", "client_decode_tok_s",
                                   "end_to_end_tok_s", "server_decode_tok_s")}
        res["svg_complete"] = f"{sum(r['svg_complete'] for r in runs)}/{len(runs)}"
        res["runs"] = runs
    res["thinking_effort"] = effort
    res["axel"] = {"output_tokens": 6862, "ttft_s": 4.50, "decode_tok_s": 78.76, "end_to_end_tok_s": 74.91}
    return res


def short(base, key, out):
    prompts = json.loads((ROOT / "prompts" / "short.json").read_text())
    rows, tok, dec_s, dn, da = [], 0, 0.0, 0, 0
    for i, p in enumerate(prompts, 1):
        # Axel's 18 requests all stopped at the 256-token limit, so ignore EOS to match
        r = chat(base, key, p, max_tokens=256, thinking=False, extra={"ignore_eos": True})
        t = r["timings"]
        tok += t.get("predicted_n", 0)
        dec_s += t.get("predicted_ms", 0) / 1000
        dn += r["draft_n"]
        da += r["draft_accepted"]
        print(f"  short {i:>2}/{len(prompts)}: {t.get('predicted_n', 0)} tok, "
              f"{r['server_decode_tok_s']} tok/s, prompt {r['server_prompt_tok_s']} tok/s", flush=True)
        rows.append({"prompt": p, "output_tokens": r["output_tokens"], "finish": r["finish"],
                     "decode_tok_s": r["server_decode_tok_s"], "ttft_s": r["ttft_s"]})
    (out / "short.json").write_text(json.dumps(rows, indent=1))
    return {"requests": len(prompts), "max_tokens": 256, "output_tokens": tok,
            "pooled_decode_tok_s": round(tok / dec_s, 2) if dec_s else 0,
            "draft_acceptance": round(da / dn, 3) if dn else None,
            "axel": {"pooled_decode_tok_s": 42.81}}


def make_log(base, key, target_tokens, seed=7):
    """Synthetic engineering log of about target_tokens with three secrets; returns (prompt, secrets)."""
    rng = random.Random(seed)
    secrets = {"calibration_checksum": f"CAL-{rng.randrange(16**8):08X}",
               "thermal_interlock_token": f"TIL-{rng.randrange(10**6):06d}-{rng.choice('QRSTUVWXYZ')}",
               "verification_signoff_key": f"VSK-{rng.randrange(16**10):010x}"}
    systems = ["pump-3", "valve-12", "chiller-A", "fan-bank-2", "psu-7", "sensor-44", "rack-9"]
    events = ["temperature nominal", "pressure within limits", "vibration sample recorded",
              "heartbeat ok", "firmware poll complete", "flow rate stable", "voltage drift 0.2%"]

    def line(i):
        return (f"2026-11-{1 + i // 40000:02d}T{(i // 3600) % 24:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z "
                f"[{rng.choice(systems)}] seq={i} {rng.choice(events)} "
                f"value={rng.uniform(0, 100):.3f}")

    # ~22 tokens per line; calibrate with /tokenize on a sample
    sample = "\n".join(line(i) for i in range(200))
    with urllib.request.urlopen(post(base, key, "/tokenize", {"content": sample}), timeout=120) as r:
        per_line = len(json.loads(r.read())["tokens"]) / 200
    n = int((target_tokens - 300) / per_line)
    lines = [line(i) for i in range(n)]
    lines.insert(int(n * 0.03), f"NOTE primary calibration checksum recorded: {secrets['calibration_checksum']}")
    lines.insert(int(n * 0.50), f"NOTE thermal interlock token issued: {secrets['thermal_interlock_token']}")
    lines.insert(int(n * 0.97), f"NOTE verification sign-off key: {secrets['verification_signoff_key']}")
    prompt = ("Below is an engineering log.\n\n" + "\n".join(lines) +
              "\n\nFrom the log above, return only a JSON object with the keys "
              "\"calibration_checksum\", \"thermal_interlock_token\" and \"verification_signoff_key\", "
              "each set to the exact value recorded in the log.")
    return prompt, secrets


def needle(base, key, out, target_tokens, seed=7):
    prompt, secrets = make_log(base, key, target_tokens, seed)
    r = chat(base, key, prompt, thinking=True, effort=50, max_tokens=4096)
    (out / "needle_answer.txt").write_text(r["content"])
    got = {}
    m = re.search(r"\{.*\}", r["content"], re.S)
    if m:
        try:
            got = json.loads(m.group(0))
        except ValueError:
            pass
    correct = sum(got.get(k) == v for k, v in secrets.items())
    return {"prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft_s"],
            "server_prompt_tok_s": r["server_prompt_tok_s"], "output_tokens": r["output_tokens"],
            "server_decode_tok_s": r["server_decode_tok_s"], "end_to_end_s": r["end_to_end_s"],
            "draft_acceptance": round(r["draft_accepted"] / r["draft_n"], 3) if r["draft_n"] else None,
            "correct": f"{correct}/3", "expected": secrets, "got": got,
            "axel": {"prompt_tokens": 127993, "ttft_s": 196.90, "correct": "3/3"}}


def prefill(base, key, out, sizes=(8192, 32768, 65536)):
    """Prompt processing only: a fresh log per size (new seed, cache_prompt off), 8 output tokens."""
    runs = []
    for i, size in enumerate(sizes):
        prompt, _ = make_log(base, key, size, seed=int(time.time()) + i)
        r = chat(base, key, prompt, thinking=False, max_tokens=8)
        runs.append({"target_tokens": size, "prompt_tokens": r["prompt_tokens"], "ttft_s": r["ttft_s"],
                     "server_prompt_tok_s": r["server_prompt_tok_s"]})
        print(json.dumps(runs[-1]), flush=True)
    return {"runs": runs}


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "get_time", "description": "Current local time in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
]
TOOL_CASES = [
    # name, prompt, expected calls as (tool, city) pairs; [] means no tool call
    ("single", "What is the weather in Berlin right now?", [("get_weather", "Berlin")]),
    ("parallel_same", "What is the weather in Berlin and in Paris right now? Look both up.",
     [("get_weather", "Berlin"), ("get_weather", "Paris")]),
    ("parallel_mixed", "What is the weather in Berlin, and what time is it in Tokyo?",
     [("get_weather", "Berlin"), ("get_time", "Tokyo")]),
    ("no_tool", "What is 17 times 23? Answer with the number only.", []),
]


def tool_request(base, key, messages, thinking):
    body = {"messages": messages, "tools": TOOLS, "stream": False, "max_tokens": 4096,
            "chat_template_kwargs": {"thinking_mode": "thinking" if thinking else "chat",
                                     **({"reasoning_effort": 50} if thinking else {})}}
    t0 = time.time()
    with urllib.request.urlopen(post(base, key, "/v1/chat/completions", body), timeout=600) as r:
        d = json.loads(r.read())
    return d, round(time.time() - t0, 2)


def tools(base, key, out):
    """OpenAI tool calling, including parallel calls (DeepSeek-V4.1-Flash-1214 feature)."""
    cases, log = [], []
    for thinking in (False, True):
        mode = "thinking" if thinking else "chat"
        for name, prompt, expected in TOOL_CASES:
            msgs = [{"role": "user", "content": prompt}]
            err, calls, msg, secs = None, [], {}, 0
            try:
                d, secs = tool_request(base, key, msgs, thinking)
                msg = d["choices"][0]["message"]
                for c in msg.get("tool_calls") or []:
                    args = json.loads(c["function"]["arguments"] or "{}")
                    calls.append((c["function"]["name"], args.get("city", "")))
            except Exception as e:  # keep going: a parser error is a result too
                err = f"{type(e).__name__}: {e}"
            norm = lambda xs: sorted((n, c.strip().lower()) for n, c in xs)
            ok = err is None and norm(calls) == norm(expected)
            if name == "no_tool" and ok:
                ok = "391" in (msg.get("content") or "")
            row = {"mode": mode, "case": name, "ok": ok, "expected": expected, "got": calls,
                   "content": (msg.get("content") or "")[:300], "seconds": secs, "error": err}
            # round trip: answer the parallel_mixed calls and check the final answer uses them
            if name == "parallel_mixed" and err is None and msg.get("tool_calls"):
                results = {"get_weather": '{"city": "Berlin", "condition": "snow", "temp_c": -3}',
                           "get_time": '{"city": "Tokyo", "local_time": "07:42"}'}
                follow = msgs + [{"role": "assistant", "content": msg.get("content") or "",
                                  "tool_calls": msg["tool_calls"]}]
                for c in msg["tool_calls"]:
                    follow.append({"role": "tool", "tool_call_id": c["id"],
                                   "content": results.get(c["function"]["name"], "{}")})
                try:
                    d2, s2 = tool_request(base, key, follow, thinking)
                    final = (d2["choices"][0]["message"].get("content") or "").replace("\u2212", "-")
                    rt_ok = "-3" in final and "07:42" in final and not d2["choices"][0]["message"].get("tool_calls")
                    row["round_trip"] = {"ok": rt_ok, "answer": final[:400], "seconds": s2}
                except Exception as e:
                    row["round_trip"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"  {mode:8} {name:15} {'OK ' if ok else 'BAD'} got={calls} "
                  f"{'rt=' + str(row['round_trip']['ok']) if 'round_trip' in row else ''} {err or ''}", flush=True)
            cases.append(row)
            log.append({"mode": mode, "case": name, "message": msg, "error": err})
    (out / "tools.json").write_text(json.dumps(log, indent=1))
    passed = sum(c["ok"] for c in cases) + sum(c.get("round_trip", {}).get("ok", False) for c in cases)
    total = len(cases) + sum("round_trip" in c for c in cases)
    return {"passed": f"{passed}/{total}", "cases": cases}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--needle-tokens", type=int, default=60000,
                    help="needle prompt size (default 60000; 127993 like Axel needs ctx 131072)")
    ap.add_argument("--effort", type=int, default=None,
                    help="pelican only: thinking on with this reasoning_effort (1-100; "
                         "low=50 medium=62 high=75 max=100). Default: thinking off, like Axel")
    ap.add_argument("--repeat", type=int, default=1, help="pelican only: number of runs (default 1)")
    ap.add_argument("tests", nargs="*", default=["pelican", "short", "needle"])
    a = ap.parse_args()
    key = os.environ.get("LLAMA_API_KEY") or sys.exit("set LLAMA_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    out = ROOT / "results" / a.label
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.json"
    summary = json.loads(path.read_text()) if path.exists() else {"label": a.label}
    for t in a.tests:
        print(f"== {t}", flush=True)
        t0 = time.time()
        if t == "pelican":
            res = pelican(base, key, out, a.effort, a.repeat)
        elif t == "short":
            res = short(base, key, out)
        elif t == "needle":
            res = needle(base, key, out, a.needle_tokens)
        elif t == "tools":
            res = tools(base, key, out)
        elif t == "prefill":
            res = prefill(base, key, out)
        else:
            sys.exit(f"unknown test {t}")
        res["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        res["wall_s"] = round(time.time() - t0, 1)
        summary[t] = res
        path.write_text(json.dumps(summary, indent=1))
        print(json.dumps(res, indent=1), flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
