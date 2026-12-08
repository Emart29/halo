"""Build an out-of-distribution test set of research-agent tasks from fresh web pages (Firecrawl), not Wikipedia.

Firecrawl searches and scrapes recent pages as markdown; each page is split into paragraphs. Questions are written
and checked by a model from another family through OpenRouter, with the same item rules as make_items.py (evidence
must be verbatim in its paragraph; unanswerable questions are checked twice). Libraries are built as in make_tasks.py.

  python web_tasks.py --pages web_pages.jsonl --out tasks_web.jsonl            # FIRECRAWL_API_KEY, OPENROUTER_API_KEY
"""

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "quote_grounding"))
from make_items import TWO_HOP_SHARE, UNANSWERABLE_SHARE, make_item  # noqa: E402
from make_tasks import OPENROUTER, build_library, still_unanswerable  # noqa: E402

FIRECRAWL = "https://api.firecrawl.dev/v2/search"
QUERIES = [
    "science discovery announced December 2026", "new medical study results December 2026",
    "space mission news December 2026", "climate report published December 2026",
    "African tech startup funding December 2026", "Nigeria economy news December 2026",
    "football transfer news December 2026", "new open source software release December 2026",
    "archaeology find announced 2026", "renewable energy project launched December 2026",
    "university research breakthrough December 2026", "public health agency report December 2026",
]
MIN_WORDS, MAX_WORDS = 40, 250


def clean_paragraphs(markdown: str) -> list[str]:
    """Prose paragraphs of a scraped page: links reduced to their text, images, headings, tables and lists dropped."""
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    out = []
    for block in re.split(r"\n\s*\n", text):
        block = " ".join(block.split())
        if not block or block.startswith(("#", "|", "-", "*", ">", "```")) or re.match(r"^\d+\.", block):
            continue
        if MIN_WORDS <= len(block.split()) <= MAX_WORDS:
            out.append(block)
    return list(dict.fromkeys(out))


def fetch_pages(key: str, per_query: int) -> list[dict]:
    pages, seen = [], set()
    for query in QUERIES:
        body = {"query": query, "limit": per_query, "scrapeOptions": {"formats": ["markdown"], "onlyMainContent": True}}
        r = requests.post(FIRECRAWL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        r.raise_for_status()
        for hit in r.json().get("data", {}).get("web", []):
            meta = hit.get("metadata") or {}
            paragraphs = clean_paragraphs(hit.get("markdown") or "")
            title = (meta.get("title") or hit.get("title") or hit["url"]).strip()
            if len(paragraphs) < 6 or hit["url"] in seen or title in {p["title"] for p in pages}:
                continue
            seen.add(hit["url"])
            pages.append({"url": hit["url"], "title": title, "published": meta.get("publishedTime"), "query": query,
                          "paragraphs": paragraphs})
    return pages


def ask_openrouter(key: str, model: str, system: str, user: str, seed: int) -> dict | None:
    body = {"model": model, "temperature": 0.7, "seed": seed, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    for attempt in range(5):
        try:
            r = requests.post(OPENROUTER, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            return json.loads(content[content.find("{"): content.rfind("}") + 1])
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(2 ** attempt)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True, help="scraped pages (written if missing, reused if present)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_query", type=int, default=6)
    ap.add_argument("--items_per_page", type=int, default=2)
    ap.add_argument("--model", default="google/gemini-3.8-flash")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    or_key = os.environ["OPENROUTER_API_KEY"]
    if not os.path.exists(args.pages):
        with open(args.pages, "w") as f:
            for page in fetch_pages(os.environ["FIRECRAWL_API_KEY"], args.per_query):
                f.write(json.dumps(page, ensure_ascii=False) + "\n")
    pages = [json.loads(line) for line in open(args.pages)]
    articles = {p["title"]: p["paragraphs"] for p in pages}
    titles = sorted(articles)
    rng = random.Random(args.seed)
    jobs = []
    for p in pages:
        for k in range(args.items_per_page):
            others = rng.sample([t for t in titles if t != p["title"]], 2)
            kind = rng.random()
            jobs.append({"id": f"web-{len(jobs)}", "title": p["title"], "paragraphs": p["paragraphs"],
                         "distractors": [rng.choice(articles[t]) for t in others],
                         "unanswerable": kind < UNANSWERABLE_SHARE,
                         "two_hop": UNANSWERABLE_SHARE <= kind < UNANSWERABLE_SHARE + TWO_HOP_SHARE,
                         "seed": rng.randrange(2**31)})

    def ask(system: str, user: str, seed: int) -> dict | None:
        return ask_openrouter(or_key, args.model, system, user, seed)

    with ThreadPoolExecutor(8) as pool:
        items = [i for i in pool.map(lambda j: make_item(j, ask), jobs) if i]
    tasks = []
    for item in items:
        evidence = [item.get("evidence", ""), item.get("evidence_b", "")]
        tasks.append({"id": item["id"], "kind": item["kind"], "title": item["title"], "question": item["question"],
                      "answers": item["answers"], "evidence": [e for e in evidence if e],
                      "library": build_library(item, articles, titles, rng)})
    with ThreadPoolExecutor(4) as pool:
        verdicts = list(pool.map(lambda t: t["answers"] or still_unanswerable(t, or_key, args.model), tasks))
    kept = [t for t, v in zip(tasks, verdicts, strict=True) if v is True or t["answers"]]
    with open(args.out, "w") as f:
        for t in kept:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    kinds = {k: sum(t["kind"] == k for t in kept) for k in ("single", "two_hop", "unanswerable")}
    print(f"{len(pages)} pages, {len(jobs)} attempts, {len(items)} items, {len(kept)} tasks {kinds} -> {args.out}")


if __name__ == "__main__":
    main()
