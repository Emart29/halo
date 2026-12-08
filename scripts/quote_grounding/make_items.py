"""Generate quote-grounded QA items from Wikipedia paragraphs (SQuAD v2 contexts, CC BY-SA 4.0).

Articles are split by a hash of their title, so train and eval items never share an article.
Each item's document is 5-7 paragraphs: most from one article, two from other articles as distractors.
Mistral Large writes one of three kinds of question: single-evidence (one sentence of a target paragraph),
two-hop (needs one sentence from each of two paragraphs; both must be quoted), or a near-miss
unanswerable question (a false premise or a detail the document does not give). Items whose evidence is
not verbatim in the document are dropped.

  python make_items.py --squad squad_v2_train.parquet squad_v2_validation.parquet \
      --split train --n 3000 --out items_train.jsonl --seed 0
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grounding import normalize_text  # noqa: E402

API = "https://api.mistral.ai/v1/chat/completions"
EVAL_SHARE = 0.15
UNANSWERABLE_SHARE = 0.25
TWO_HOP_SHARE = 0.3

ANSWERABLE_TASK = (
    "You write reading-comprehension test items. Below is a document and, separately, its TARGET paragraph.\n"
    "Write one question that can only be answered from the TARGET paragraph and that needs more than "
    "copying the first words of a sentence. Avoid yes/no questions.\n"
    'Return JSON: {"question": str, "answer": "<short answer, at most 8 words>", '
    '"evidence": "<one full sentence copied character for character from the TARGET paragraph that supports the answer>"}'
)
ANSWERABILITY_CHECK = (
    "You check reading-comprehension items. Read the document and the question. Decide strictly whether the "
    "document states or directly implies the answer.\n"
    'Return JSON: {"answerable": true|false, "answer": "<the answer if answerable, else empty>"}'
)
TWO_HOP_TASK = (
    "You write hard reading-comprehension test items. Below is a document and two TARGET paragraphs from it.\n"
    "Write one question whose answer needs one fact from TARGET A and one fact from TARGET B together "
    "(neither paragraph alone is enough). Avoid yes/no questions.\n"
    'Return JSON: {"question": str, "answer": "<short answer, at most 10 words>", '
    '"evidence_a": "<one full sentence copied exactly from TARGET A>", '
    '"evidence_b": "<one full sentence copied exactly from TARGET B>"}'
)
UNANSWERABLE_TASK = (
    "You write hard reading-comprehension test items. Below is a document.\n"
    "Write one question that sounds answerable from the document but is NOT: either it rests on a false premise "
    "that contradicts or twists a detail in the document, or it asks for a specific detail (a number, date, name) "
    "that the document never gives about an entity it does mention. A careless reader should be tempted to answer.\n"
    'Return JSON: {"question": str}'
)


def article_split(title: str) -> str:
    bucket = int(hashlib.sha256(title.encode()).hexdigest(), 16) % 1000
    return "eval" if bucket < EVAL_SHARE * 1000 else "train"


def load_articles(paths: list[str]) -> dict[str, list[str]]:
    """title -> unique paragraphs, in first-seen order."""
    articles: dict[str, list[str]] = {}
    for path in paths:
        frame = pd.read_parquet(path, columns=["title", "context"])
        for title, context in zip(frame["title"], frame["context"]):
            paragraphs = articles.setdefault(title, [])
            if context not in paragraphs:
                paragraphs.append(context)
    return {t: p for t, p in articles.items() if len(p) >= 3}


def ask_mistral(key: str, model: str, system: str, user: str, seed: int) -> dict | None:
    body = {"model": model, "temperature": 0.7, "random_seed": seed, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    for attempt in range(5):
        try:
            r = requests.post(API, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=300)
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        try:
            content = r.json()["choices"][0]["message"]["content"]
            if isinstance(content, list):  # reasoning models return typed chunks; keep the text ones
                content = "".join(c.get("text", "") for c in content if c.get("type") == "text")
            return json.loads(content)
        except (KeyError, TypeError, json.JSONDecodeError):
            return None
    return None


def make_item(job: dict, ask) -> dict | None:
    """One item from a job; `ask(system, user, seed)` returns the generator's JSON reply or None."""
    rng = random.Random(job["seed"])
    paragraphs = job["paragraphs"]
    picks = rng.sample(range(len(paragraphs)), min(len(paragraphs), rng.choice([4, 5])))
    target, target_b = picks[0], picks[1]
    blocks = [paragraphs[i] for i in picks] + job["distractors"]
    rng.shuffle(blocks)
    document = "\n\n".join(blocks)

    if job["unanswerable"]:
        out = ask(UNANSWERABLE_TASK, f"Document:\n{document}", job["seed"])
        if not out or not isinstance(out.get("question"), str):
            return None
        check = ask(ANSWERABILITY_CHECK,
                            f"Document:\n{document}\n\nQuestion: {out['question']}", job["seed"] + 1)
        if not check or check.get("answerable") is not False:  # keep only items the checker agrees are unanswerable
            return None
        return {"id": job["id"], "title": job["title"], "kind": "unanswerable", "document": document,
                "question": out["question"].strip(), "answers": [], "evidence": ""}

    if job["two_hop"]:
        user = (f"Document:\n{document}\n\nTARGET A:\n{paragraphs[target]}\n\nTARGET B:\n{paragraphs[target_b]}")
        out = ask(TWO_HOP_TASK, user, job["seed"])
        keys = ("question", "answer", "evidence_a", "evidence_b")
        if not out or not all(isinstance(out.get(k), str) for k in keys):
            return None
        if normalize_text(out["evidence_a"]) not in normalize_text(paragraphs[target]) or \
                normalize_text(out["evidence_b"]) not in normalize_text(paragraphs[target_b]):
            return None
        return {"id": job["id"], "title": job["title"], "kind": "two_hop", "document": document,
                "question": out["question"].strip(), "answers": [out["answer"].strip()],
                "evidence": out["evidence_a"].strip(), "evidence_b": out["evidence_b"].strip()}

    user = f"Document:\n{document}\n\nTARGET paragraph:\n{paragraphs[target]}"
    out = ask(ANSWERABLE_TASK, user, job["seed"])
    if not out or not all(isinstance(out.get(k), str) for k in ("question", "answer", "evidence")):
        return None
    if normalize_text(out["evidence"]) not in normalize_text(paragraphs[target]):
        return None
    return {"id": job["id"], "title": job["title"], "kind": "single", "document": document,
            "question": out["question"].strip(), "answers": [out["answer"].strip()], "evidence": out["evidence"].strip()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--squad", nargs="+", required=True)
    ap.add_argument("--split", choices=["train", "eval"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="mistral-large-latest")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    key = os.environ["MISTRAL_API_KEY"]

    articles = {t: p for t, p in load_articles(args.squad).items() if article_split(t) == args.split}
    titles = sorted(articles)
    rng = random.Random(args.seed)
    jobs = []
    for k in range(int(args.n * 1.25)):  # headroom for dropped items
        title = rng.choice(titles)
        other_titles = rng.sample([t for t in titles if t != title], 2)
        distractors = [rng.choice(articles[t]) for t in other_titles]
        kind = rng.random()
        jobs.append({"id": f"{args.split}-{args.seed}-{k}", "title": title, "paragraphs": articles[title],
                     "distractors": distractors, "unanswerable": kind < UNANSWERABLE_SHARE,
                     "two_hop": UNANSWERABLE_SHARE <= kind < UNANSWERABLE_SHARE + TWO_HOP_SHARE,
                     "seed": rng.randrange(2**31)})

    kept = 0
    with open(args.out, "w") as f, ThreadPoolExecutor(args.workers) as pool:
        for item in pool.map(lambda j: make_item(j, lambda system, user, seed: ask_mistral(key, args.model, system, user, seed)), jobs):
            if item and kept < args.n:
                f.write(json.dumps(item) + "\n")
                kept += 1
    print(f"{len(titles)} {args.split} articles, {len(jobs)} attempts, {kept} items -> {args.out}")


if __name__ == "__main__":
    main()
