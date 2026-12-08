"""Sample k replies per item from an OpenAI-compatible chat endpoint, score them, write offline GRPO rows.

The Mistral API serves ministral-8b-2512, the same weights as mistralai/Ministral-3-8B-Instruct-2512,
so the base model's own replies can be collected without a GPU. Any vLLM server works too
(--url http://localhost:8000/v1/chat/completions --model <served name>).

  python sample_completions.py --items items_train.jsonl --k 8 --out train_offline_grpo.jsonl
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grounding import build_prompt, score_reply  # noqa: E402


def chat(url: str, key: str | None, model: str, messages: list[dict], n: int, temperature: float,
         max_tokens: int, seed: int, no_think: bool = False) -> list[str]:
    body = {"model": model, "messages": messages, "n": n, "temperature": temperature, "top_p": 0.95,
            "max_tokens": max_tokens, "random_seed" if "mistral.ai" in url else "seed": seed}
    if no_think:  # Qwen3-style templates: answer directly, without a reasoning block
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    for attempt in range(6):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=300)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        out = []
        for choice in r.json()["choices"]:
            content = choice["message"]["content"]
            if isinstance(content, list):
                content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
            out.append(content or "")
        return out
    raise RuntimeError(f"{url} kept failing after retries")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--url", default="https://api.mistral.ai/v1/chat/completions")
    ap.add_argument("--model", default="ministral-8b-2512")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no_think", action="store_true", help="turn off the chat template's thinking mode (Qwen3)")
    args = ap.parse_args()
    key = os.environ.get("MISTRAL_API_KEY") if "mistral.ai" in args.url else None
    items = [json.loads(line) for line in open(args.items)]

    def run(item: dict) -> dict:
        prompt = build_prompt(item["document"], item["question"])
        seed = abs(hash(item["id"])) % (2**31)
        replies = chat(args.url, key, args.model, prompt, args.k, args.temperature, args.max_tokens, seed, args.no_think)
        scores = [score_reply(r, item) for r in replies]
        return {"id": item["id"], "prompt": prompt,
                "completions": [[{"role": "assistant", "content": r}] for r in replies],
                "rewards": [s["reward"] for s in scores], "parts": scores}

    with open(args.out, "w") as f, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(run, items):
            f.write(json.dumps(row) + "\n")
    print(f"{len(items)} items x {args.k} -> {args.out}")


if __name__ == "__main__":
    main()
