"""Turn quote-grounded QA items into research-agent tasks: each question gets a library of about 24 paragraphs.

The library holds the item's own document, more paragraphs of the same article and paragraphs of two other
articles of the same split (make_items.py splits articles by a hash of the title, so train and eval share none).
Paragraphs are shuffled and numbered P1..Pn. Unanswerable questions are checked again against the whole library
by a model from another family (OpenRouter), since the added paragraphs could contain the answer; the ones it
finds answerable are dropped.

  python make_tasks.py --items items_train.jsonl --squad squad_v2_train.parquet squad_v2_validation.parquet \
      --split train --out tasks_train.jsonl
"""

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quote_grounding"))
from make_items import ANSWERABILITY_CHECK, article_split, load_articles  # noqa: E402

OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
LIBRARY_SIZE = 24
OTHER_ARTICLES = 2


def build_library(item: dict, articles: dict[str, list[str]], titles: list[str], rng: random.Random) -> list[str]:
    own = [p for p in item["document"].split("\n\n") if p.strip()]
    seen = set(own)
    same_article = [p for p in articles.get(item["title"], []) if p not in seen]
    rng.shuffle(same_article)
    others = rng.sample([t for t in titles if t != item["title"]], OTHER_ARTICLES)
    room = LIBRARY_SIZE - len(own)
    extra = same_article[: room // 2]
    for title in others:
        pool = [p for p in articles[title] if p not in seen]
        extra += rng.sample(pool, min(len(pool), (room - len(extra)) // (OTHER_ARTICLES - others.index(title))))
    library = own + extra
    rng.shuffle(library)
    return library


def still_unanswerable(task: dict, key: str, model: str) -> bool | None:
    """The checker's verdict on the full library, or None if it gave no usable answer."""
    document = "\n\n".join(task["library"])
    body = {"model": model, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": ANSWERABILITY_CHECK},
                         {"role": "user", "content": f"Document:\n{document}\n\nQuestion: {task['question']}"}]}
    for attempt in range(5):
        try:
            r = requests.post(OPENROUTER, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            verdict = json.loads(content[content.find("{"): content.rfind("}") + 1])
            return verdict.get("answerable") is False
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(2 ** attempt)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--squad", nargs="+", required=True)
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checker", default="google/gemini-3.8-flash")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    articles = {t: p for t, p in load_articles(args.squad).items() if article_split(t) == args.split}
    titles = sorted(articles)
    rng = random.Random(args.seed)
    tasks = []
    for line in open(args.items):
        item = json.loads(line)
        evidence = [item.get("evidence", ""), item.get("evidence_b", "")]
        tasks.append({"id": item["id"], "kind": item["kind"], "title": item["title"], "question": item["question"],
                      "answers": item["answers"], "evidence": [e for e in evidence if e],
                      "library": build_library(item, articles, titles, rng)})

    key = os.environ["OPENROUTER_API_KEY"]
    unanswerable = [t for t in tasks if not t["answers"]]
    with ThreadPoolExecutor(args.workers) as pool:
        verdicts = dict(zip((t["id"] for t in unanswerable),
                            pool.map(lambda t: still_unanswerable(t, key, args.checker), unanswerable)))
    for task in unanswerable:  # one slow pass over the checks that failed, usually on rate limits
        if verdicts[task["id"]] is None:
            verdicts[task["id"]] = still_unanswerable(task, key, args.checker)
    kept = [t for t in tasks if t["answers"] or verdicts[t["id"]] is True]
    with open(args.out, "w") as f:
        for task in kept:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")
    dropped = sum(v is False for v in verdicts.values())
    unknown = sum(v is None for v in verdicts.values())
    print(f"{len(tasks)} tasks; unanswerable re-check: {dropped} became answerable, {unknown} unchecked (both "
          f"dropped); {len(kept)} kept -> {args.out}")


if __name__ == "__main__":
    main()
