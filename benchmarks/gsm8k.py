"""GSM8K accuracy against a running vLLM server, to compare checkpoints (BF16 / FP8 / INT8).

Usage: python gsm8k.py --model NAME [--url http://localhost:8000] [--out result.json] [--limit N]

Zero-shot chat prompt, greedy decoding, 1,024 max tokens, 64 requests in flight; the answer is
the last number in the reply. The absolute score depends on this prompt; use it to compare
weight formats on the same setup, not as a published benchmark number.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import re
import time
import urllib.request

DATA = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
PROMPT = (
    "Solve the following math problem step by step. "
    "End your reply with a line of the form 'The answer is N.'\n\n{q}"
)
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_number(text: str) -> str | None:
    m = NUM.findall(text.replace("$", ""))
    return m[-1].replace(",", "").rstrip(".") if m else None


def same(a: str | None, b: str) -> bool:
    if a is None:
        return False
    try:
        return abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return a == b


async def main() -> None:
    import aiohttp

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--out", default="gsm8k.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=64)
    a = ap.parse_args()

    cache = pathlib.Path.home() / "data" / "gsm8k_test.jsonl"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA, cache)
    items = [json.loads(ln) for ln in cache.read_text().splitlines() if ln.strip()]
    if a.limit:
        items = items[: a.limit]

    sem = asyncio.Semaphore(a.concurrency)
    results: list[dict] = [{}] * len(items)

    async def one(i: int, s: aiohttp.ClientSession) -> None:
        q, gold = (
            items[i]["question"],
            items[i]["answer"].split("####")[-1].strip().replace(",", ""),
        )
        body = {
            "model": a.model,
            "messages": [{"role": "user", "content": PROMPT.format(q=q)}],
            "temperature": 0,
            "max_tokens": 1024,
        }
        async with sem:
            for attempt in range(3):
                try:
                    async with s.post(a.url + "/v1/chat/completions", json=body) as r:
                        reply = (await r.json())["choices"][0]["message"]["content"] or ""
                    break
                except Exception as e:  # noqa: BLE001
                    reply = f"ERROR {e}"
                    await asyncio.sleep(2)
        pred = last_number(reply)
        results[i] = {"gold": gold, "pred": pred, "ok": same(pred, gold)}

    t0 = time.time()
    timeout = aiohttp.ClientTimeout(total=None, sock_read=600)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        await asyncio.gather(*(one(i, s) for i in range(len(items))))
    acc = sum(r["ok"] for r in results) / len(results)
    out = {
        "model": a.model,
        "n": len(results),
        "accuracy": acc,
        "seconds": round(time.time() - t0, 1),
        "results": results,
    }
    pathlib.Path(a.out).write_text(json.dumps(out))
    print(f"gsm8k {a.model}: {acc:.4f} on {len(results)} in {out['seconds']} s")


if __name__ == "__main__":
    asyncio.run(main())
