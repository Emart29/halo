"""General-skills regression check against an OpenAI-compatible chat endpoint: GSM8K maths and MMLU knowledge.

Greedy decoding; a fixed random sample of each test set (seeded), so base and trained models see the same questions.

  python general_check.py --url http://localhost:8000/v1/chat/completions --model base --out general_base.json
"""

import argparse
import json
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rollout import Chat  # noqa: E402

GSM8K_PROMPT = "Solve the problem. Think step by step, then give the final number on the last line as 'Answer: <number>'.\n\n"
MMLU_PROMPT = "Answer the multiple-choice question. Reply with the letter of the correct option only.\n\n"
LETTERS = "ABCD"


def _last_number(text: str) -> str | None:
    tail = text.split("Answer:")[-1]
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail) or re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def gsm8k(chat: Chat, n: int, seed: int, workers: int) -> dict:
    rows = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed).select(range(n))

    def one(row) -> bool:
        reply = chat([{"role": "user", "content": GSM8K_PROMPT + row["question"]}], temperature=0.0)[0]
        gold = row["answer"].split("####")[-1].strip().replace(",", "")
        got = _last_number(reply)
        return got is not None and float(got) == float(gold)

    with ThreadPoolExecutor(workers) as pool:
        hits = list(pool.map(one, rows))
    return {"n": n, "accuracy": round(sum(hits) / n, 4)}


def mmlu(chat: Chat, n: int, seed: int, workers: int) -> dict:
    rows = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=seed).select(range(n))

    def one(row) -> bool:
        options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(row["choices"]))
        reply = chat([{"role": "user", "content": f"{MMLU_PROMPT}{row['question']}\n{options}"}], temperature=0.0)[0]
        match = re.search(r"\b([ABCD])\b", reply.strip())
        return bool(match) and LETTERS.index(match.group(1)) == row["answer"]

    with ThreadPoolExecutor(workers) as pool:
        hits = list(pool.map(one, rows))
    return {"n": n, "accuracy": round(sum(hits) / n, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gsm8k_n", type=int, default=300)
    ap.add_argument("--mmlu_n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--no_think", action="store_true")
    args = ap.parse_args()
    random.seed(args.seed)
    chat = Chat(args.url, args.model, None, 0.0, args.no_think)
    result = {"model": args.model, "gsm8k": gsm8k(chat, args.gsm8k_n, args.seed, args.workers),
              "mmlu": mmlu(chat, args.mmlu_n, args.seed, args.workers)}
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
