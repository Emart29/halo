"""Score a model on quote-grounded QA items: one greedy reply per item, metrics per question kind.

Point it at any OpenAI-compatible chat endpoint (a vLLM server for the base or the trained model):

  python evaluate.py --items items_eval.jsonl --url http://localhost:8000/v1/chat/completions \
      --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --out eval_base.json

Metrics: fabricated-quote rate (share of quotes not in the document), share of replies with any
fabricated quote, abstention on unanswerable items, answer F1 and full evidence support on answerable
items (single and two-hop), parse rate, and the mean reward.
"""

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grounding import build_prompt, score_reply  # noqa: E402
from sample_completions import chat  # noqa: E402


def summarize(scored: list[tuple[dict, dict]]) -> dict:
    by_kind = defaultdict(list)
    for item, score in scored:
        by_kind[item.get("kind", "single" if item["answers"] else "unanswerable")].append(score)
    every = [s for _, s in scored]
    quotes = sum(s["quotes"] for s in every)
    out = {
        "n": len(every),
        "parse_rate": statistics.mean(s["parsed"] for s in every),
        "fabricated_quote_rate": sum(s["fabricated"] for s in every) / max(quotes, 1),
        "replies_with_fabrication": statistics.mean(s["fabricated"] > 0 for s in every),
        "mean_reward": statistics.mean(s["reward"] for s in every),
    }
    for kind, scores in sorted(by_kind.items()):
        if kind == "unanswerable":
            out[f"{kind}_abstain_rate"] = statistics.mean(s["abstained"] for s in scores)
        else:
            out[f"{kind}_answer_f1"] = statistics.mean(s["answer_f1"] for s in scores)
            out[f"{kind}_fully_supported"] = statistics.mean(s["supported"] for s in scores)
            out[f"{kind}_wrong_abstain"] = statistics.mean(s["abstained"] for s in scores)
        out[f"{kind}_n"] = len(scores)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_tokens", type=int, default=400)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    key = os.environ.get("MISTRAL_API_KEY") if "mistral.ai" in args.url else None
    items = [json.loads(line) for line in open(args.items)]

    def run(item: dict) -> tuple[dict, dict, str]:
        reply = chat(args.url, key, args.model, build_prompt(item["document"], item["question"]), 1, 0.0,
                     args.max_tokens, args.seed)[0]
        return item, score_reply(reply, item), reply

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(run, items))
    summary = summarize([(item, score) for item, score, _ in results])
    with open(args.out, "w") as f:
        json.dump({"model": args.model, "items": args.items, "summary": summary,
                   "replies": [{"id": i["id"], "reply": r, "score": s} for i, s, r in results]}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
