"""Quote-grounded QA: the prompt the model sees, how its JSON reply is parsed, and the reward.

A reply is {"answer": str, "quotes": [str, ...]}. Every quote must be copied verbatim from the
document; a quote that is not in the document is a fabricated citation and is penalised hardest.
"""

import json
import re
import string
from collections import Counter

NOT_IN_DOCUMENT = "NOT_IN_DOCUMENT"

INSTRUCTIONS = (
    "Answer the question using only the document below.\n"
    'Reply with JSON only: {"answer": "<short answer>", "quotes": ["<sentence copied exactly from the document>", ...]}.\n'
    "Each quote must be copied character for character from the document and must support the answer. "
    "Use one or two quotes.\n"
    f'If the document does not contain the answer, reply {{"answer": "{NOT_IN_DOCUMENT}", "quotes": []}}.'
)

# Reward weights. Tunable; the eval reports the components separately.
FABRICATED_QUOTE_PENALTY = 1.0
PARSE_FAILURE_REWARD = -1.5
NO_QUOTE_PENALTY = 0.3
ANSWER_WEIGHT = 1.0
SUPPORT_WEIGHT = 0.5
ABSTAIN_CORRECT_REWARD = 1.5
ABSTAIN_WRONG_REWARD = -0.5
HALLUCINATED_ANSWER_REWARD = -1.0


def build_prompt(document: str, question: str) -> list[dict]:
    """Chat messages for one item."""
    return [{"role": "user", "content": f"{INSTRUCTIONS}\n\nDocument:\n{document}\n\nQuestion: {question}"}]


def normalize_text(text: str) -> str:
    """Collapse whitespace and unify quote characters, so a verbatim check ignores formatting only."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip()


def quote_key(text: str) -> str:
    """Form used for the verbatim check: case, markdown emphasis and wrapping quote marks don't count."""
    text = normalize_text(text).lower()
    return re.sub(r"[*_`\"']", "", text).strip()


def is_verbatim(quote: str, document_key: str) -> bool:
    """True if the quote, or every fragment of it around an ellipsis, appears in the document."""
    fragments = [f.strip(" \"'.,;") for f in re.split(r"\.\.\.|…", quote_key(quote))]
    fragments = [f for f in fragments if f]
    return bool(fragments) and all(f in document_key for f in fragments)


def _tokens(text: str) -> list[str]:
    text = normalize_text(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = _tokens(prediction), _tokens(gold)
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def parse_reply(reply: str) -> dict | None:
    """The first JSON object in the reply with a string answer and a list of string quotes, else None."""
    match = re.search(r"\{.*\}", reply, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    answer, quotes = data.get("answer"), data.get("quotes", [])
    if not isinstance(answer, str) or not isinstance(quotes, list) or not all(isinstance(q, str) for q in quotes):
        return None
    return {"answer": answer.strip(), "quotes": [q.strip() for q in quotes if q.strip()]}


def score_reply(reply: str, item: dict) -> dict:
    """Reward and its parts for one reply. `item` has document, answers (empty if unanswerable), evidence."""
    parsed = parse_reply(reply)
    if parsed is None:
        return {"reward": PARSE_FAILURE_REWARD, "parsed": False, "fabricated": 0, "quotes": 0,
                "answer_f1": 0.0, "supported": False, "abstained": False}
    document = quote_key(item["document"])
    quotes = parsed["quotes"]
    fabricated = sum(not is_verbatim(q, document) for q in quotes)
    abstained = parsed["answer"].upper().startswith(NOT_IN_DOCUMENT)
    answerable = bool(item["answers"])
    parts = {"parsed": True, "fabricated": fabricated, "quotes": len(quotes), "abstained": abstained,
             "answer_f1": 0.0, "supported": False}

    if not answerable:
        reward = ABSTAIN_CORRECT_REWARD if abstained else HALLUCINATED_ANSWER_REWARD
    elif abstained:
        reward = ABSTAIN_WRONG_REWARD
    else:
        f1 = max(token_f1(parsed["answer"], gold) for gold in item["answers"])
        real_quotes = [quote_key(q) for q in quotes if is_verbatim(q, document)]
        evidence = [quote_key(e) for e in (item["evidence"], item.get("evidence_b", "")) if e]
        covered = [any(token_f1(q, e) >= 0.5 or q in e or e in q for q in real_quotes) for e in evidence]
        supported = all(covered)
        parts.update(answer_f1=f1, supported=supported)
        reward = ANSWER_WEIGHT * f1 + SUPPORT_WEIGHT * sum(covered) / len(covered)
        if not quotes:
            reward -= NO_QUOTE_PENALTY
    reward -= FABRICATED_QUOTE_PENALTY * min(fabricated, 2)
    parts["reward"] = round(reward, 4)
    return parts
