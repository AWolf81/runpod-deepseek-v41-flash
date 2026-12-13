#!/usr/bin/env python3
"""Small, repeatable quality + speed eval against an OpenAI-compatible llama-server.

Runs a fixed sample of GSM8K test questions (grade-school math, exact numeric answer),
records accuracy, token counts and decode speed, and writes results/<label>.json so runs
of different quants or settings can be compared with --compare.

Standard library only. Usage:
  BASE_URL=https://<pod-id>-8000.proxy.runpod.net LLAMA_API_KEY=... \
    scripts/eval.py --label UD-Q2_K_XL-ncmoe28 [-n 50] [--effort 50]
  scripts/eval.py --compare            # table of all results/*.json
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GSM8K_URL = ("https://raw.githubusercontent.com/openai/grade-school-math/master/"
             "grade_school_math/data/test.jsonl")
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "results" / "gsm8k_test.jsonl"
PROMPT = ("Solve the following math problem. Give the final answer as a plain number on the "
          "last line in the form 'Answer: <number>'.\n\n{q}")


def load_gsm8k():
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GSM8K_URL, timeout=60) as r:
            CACHE.write_bytes(r.read())
    rows = [json.loads(line) for line in CACHE.read_text().splitlines() if line.strip()]
    for r in rows:
        r["gold"] = norm(r["answer"].split("####")[-1])
    return rows


def norm(s):
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def extract(text):
    m = re.findall(r"Answer:\s*\**\s*([-$\d.,]+)", text)
    if not m:
        m = re.findall(r"\\boxed\{([-$\d.,]+)\}", text)
    if not m:
        m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return norm(m[-1]) if m else ""


def ask(base, key, question, max_tokens, effort):
    body = {
        "messages": [{"role": "user", "content": PROMPT.format(q=question)}],
        "max_tokens": max_tokens,
        "stream": True,
        "cache_prompt": False,
    }
    if effort is not None:
        body["chat_template_kwargs"] = {"reasoning_effort": effort}
    req = urllib.request.Request(
        f"{base}/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                 # RunPod's Cloudflare proxy rejects the default Python-urllib agent (error 1010)
                 "User-Agent": "llama-eval/1.0"})
    content, reasoning, timings, finish = [], [], {}, None
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ev = json.loads(line[6:])
            timings = ev.get("timings", timings)
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                content.append(d.get("content") or "")
                reasoning.append(d.get("reasoning_content") or "")
                finish = ch.get("finish_reason") or finish
    return {"content": "".join(content), "reasoning_chars": len("".join(reasoning)),
            "timings": timings, "finish": finish, "wall_s": round(time.time() - t0, 1)}


def run(args):
    key = os.environ.get("LLAMA_API_KEY") or sys.exit("set LLAMA_API_KEY")
    base = re.sub(r"/(v1)?/?$", "", os.environ.get("BASE_URL", "http://localhost:8000"))
    rows = load_gsm8k()
    sample = random.Random(args.seed).sample(rows, args.n)
    out_path = ROOT / "results" / f"{args.label}.json"
    items = []

    def one(i_row):
        i, row = i_row
        try:
            r = ask(base, key, row["question"], args.max_tokens, args.effort)
        except Exception as e:  # keep going; count as wrong
            msg = str(e)
            if hasattr(e, "read"):
                msg += " " + e.read()[:200].decode(errors="replace")
            print(f"[{i + 1:>3}/{args.n}] request failed: {msg}", flush=True)
            r = {"content": "", "error": msg, "timings": {}, "finish": "error", "wall_s": 0}
        r["pred"] = extract(r["content"])
        r["gold"] = row["gold"]
        r["correct"] = r["pred"] == r["gold"]
        t = r["timings"]
        print(f"[{i + 1:>3}/{args.n}] {'OK ' if r['correct'] else 'BAD'} gold={r['gold']:>8} "
              f"pred={r['pred'] or '-':>8} gen={t.get('predicted_n', 0):>5} "
              f"{t.get('predicted_per_second', 0):6.1f} tok/s {r['wall_s']:>6}s "
              f"{r['finish']}", flush=True)
        r["question"] = row["question"]
        return r

    t0 = time.time()
    with ThreadPoolExecutor(args.concurrency) as ex:
        items = list(ex.map(one, enumerate(sample)))
    wall = time.time() - t0

    gen = [it["timings"].get("predicted_n", 0) for it in items]
    tps = [it["timings"].get("predicted_per_second", 0) for it in items if it["timings"]]
    pps = [it["timings"].get("prompt_per_second", 0) for it in items if it["timings"]]
    summary = {
        "label": args.label, "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task": "gsm8k", "n": args.n, "seed": args.seed, "effort": args.effort,
        "max_tokens": args.max_tokens, "concurrency": args.concurrency,
        "accuracy": round(sum(it["correct"] for it in items) / args.n, 4),
        "truncated": sum(it["finish"] == "length" for it in items),
        "errors": sum(it["finish"] == "error" for it in items),
        "avg_gen_tokens": round(sum(gen) / len(gen)),
        "avg_decode_tok_s": round(sum(tps) / len(tps), 2) if tps else 0,
        "avg_prompt_tok_s": round(sum(pps) / len(pps), 2) if pps else 0,
        "draft_acceptance": (round(sum(it["timings"].get("draft_n_accepted", 0) for it in items)
                                   / dn, 3) if (dn := sum(it["timings"].get("draft_n", 0) for it in items)) else None),
        "wall_min": round(wall / 60, 1),
    }
    out_path.write_text(json.dumps({"summary": summary, "items": items}, indent=1))
    print(json.dumps(summary, indent=1))
    print(f"saved {out_path}")


def compare():
    rows = []
    for p in sorted((ROOT / "results").glob("*.json")):
        try:
            rows.append(json.loads(p.read_text())["summary"])
        except (KeyError, ValueError):
            continue
    cols = ["label", "date", "n", "effort", "accuracy", "truncated", "avg_gen_tokens",
            "avg_decode_tok_s", "avg_prompt_tok_s", "wall_min"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--label", help="name for this run, e.g. UD-Q2_K_XL-ncmoe28")
    ap.add_argument("-n", type=int, default=50, help="questions (default 50)")
    ap.add_argument("--seed", type=int, default=1234, help="sample seed; keep fixed to compare")
    ap.add_argument("--effort", type=int, default=50,
                    help="reasoning_effort 1-100 (default 50=low; server default is 75)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="parallel requests; 1 gives clean per-request speed")
    ap.add_argument("--compare", action="store_true", help="print a table of saved results")
    a = ap.parse_args()
    if a.compare:
        compare()
    elif not a.label:
        ap.error("--label is required")
    else:
        run(a)
