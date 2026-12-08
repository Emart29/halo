"""Run the research agent against an OpenAI-compatible chat endpoint.

  eval      one greedy episode per task; writes every episode and prints the summary metrics.
  branches  offline GRPO rows from step-level groups: one episode per task, and at each of its decision points k
            sampled replies from the same history, each finished by a rollout at --rollout_temperature (greedy by
            default, so a later sampling slip does not blur the score of the reply being compared) and scored with the
            episode reward. A row's prompt is the shared history (tool results included), its completions are the
            k single replies, so Halo's offline GRPO trains only on the agent's own tokens.

The Mistral API serves ministral-8b-2512, the weights of mistralai/Ministral-3-8B-Instruct-2512; a vLLM server
works the same way (--url http://localhost:8000/v1/chat/completions --model <served name>).

  python rollout.py eval --tasks tasks_eval.jsonl --out episodes_base.jsonl
  python rollout.py branches --tasks tasks_train.jsonl --k 6 --out train_branches.jsonl
"""

import argparse
import copy
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_env import Episode, parse_action  # noqa: E402

MAX_TOKENS = 400


class Chat:
    def __init__(self, url: str, model: str, key: str | None, min_p: float, no_think: bool = False,
                 extra_body: dict | None = None):
        self.url, self.model, self.min_p, self.no_think = url, model, min_p, no_think
        self.extra_body = extra_body or {}
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    def __call__(self, messages: list[dict], n: int = 1, temperature: float = 0.0, seed: int = 0) -> list[str]:
        body = {"model": self.model, "messages": messages, "n": n, "temperature": temperature,
                "max_tokens": MAX_TOKENS, "random_seed" if "mistral.ai" in self.url else "seed": seed}
        if self.no_think:  # Qwen3-style templates: answer directly, without a reasoning block
            body["chat_template_kwargs"] = {"enable_thinking": False}
        body.update(self.extra_body)
        if temperature > 0:
            body["top_p"] = 0.95
            if "mistral.ai" not in self.url:  # vLLM: drop the near-zero tail that turns long sampled turns into noise
                body["min_p"] = self.min_p
        for attempt in range(7):
            try:
                r = requests.post(self.url, headers=self.headers, json=body, timeout=300)
            except requests.RequestException:
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            return [_text(c["message"]["content"]) for c in r.json()["choices"]]
        raise RuntimeError(f"{self.url} kept failing after retries")


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(c.get("text", "") for c in content if c.get("type") == "text")
    return content or ""


def play(episode: Episode, chat: Chat, temperature: float, seed: int) -> Episode:
    while not episode.done:
        reply = chat(episode.messages, temperature=temperature, seed=seed + len(episode.actions))[0]
        episode.step(reply)
    return episode


def branch_rows(task: dict, chat: Chat, k: int, temperature: float, rollout_temperature: float,
                seed: int) -> list[dict]:
    trunk = Episode(task)
    histories = []
    while not trunk.done:
        histories.append(copy.deepcopy(trunk))
        trunk.step(chat(trunk.messages, temperature=rollout_temperature, seed=seed + len(trunk.actions))[0])
    rows = []
    for depth, start in enumerate(histories):
        replies = chat(start.messages, n=k, temperature=temperature, seed=seed + 1000 * (depth + 1))
        rewards, parts = [], []
        for j, reply in enumerate(replies):
            branch = copy.deepcopy(start)
            branch.step(reply)
            play(branch, chat, rollout_temperature, seed + 1000 * (depth + 1) + 100 * (j + 1))
            rewards.append(branch.reward)
            parts.append(branch.parts)
        rows.append({"id": f"{task['id']}-d{depth}", "task_id": task["id"], "kind": task["kind"], "depth": depth,
                     "prompt": start.messages, "completions": [[{"role": "assistant", "content": r}] for r in replies],
                     "rewards": rewards, "parts": parts})
    return rows


def summarize(episodes: list[dict]) -> dict:
    def mean(xs):
        return round(statistics.mean(xs), 4) if xs else None

    by_kind = {k: [e for e in episodes if e["kind"] == k] for k in ("single", "two_hop", "unanswerable")}
    answered = [e for e in episodes if e["parts"].get("quotes")]
    return {
        "n": len(episodes),
        "mean_reward": mean([e["reward"] for e in episodes]),
        "parse_rate": mean([float(e["parts"]["parsed"]) for e in episodes]),
        "out_of_actions_rate": mean([float(e["parts"]["out_of_actions"]) for e in episodes]),
        "mean_tool_calls": mean([e["parts"]["tool_calls"] for e in episodes]),
        "fabricated_quote_rate": round(sum(e["parts"]["fabricated"] for e in answered)
                                       / max(sum(e["parts"]["quotes"] for e in answered), 1), 4),
        **{f"{kind}_answer_f1": mean([e["parts"]["answer_f1"] for e in by_kind[kind]]) for kind in ("single", "two_hop")},
        **{f"{kind}_fully_supported": mean([float(e["parts"]["supported"]) for e in by_kind[kind]])
           for kind in ("single", "two_hop")},
        "unanswerable_abstain_rate": mean([float(e["parts"]["abstained"]) for e in by_kind["unanswerable"]]),
        "answerable_wrong_abstain_rate": mean([float(e["parts"]["abstained"]) for e in by_kind["single"] + by_kind["two_hop"]]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["eval", "branches"])
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--min_p", type=float, default=0.05)
    ap.add_argument("--rollout_temperature", type=float, default=0.0)
    ap.add_argument("--url", default="https://api.mistral.ai/v1/chat/completions")
    ap.add_argument("--model", default="ministral-8b-2512")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_think", action="store_true", help="turn off the chat template's thinking mode (Qwen3)")
    ap.add_argument("--skip_errors", action="store_true",
                    help="eval mode: leave out tasks whose API calls keep failing, and count them in the summary")
    ap.add_argument("--extra_body", type=json.loads, default=None,
                    help='JSON merged into every request, e.g. \'{"reasoning": {"enabled": false}}\' for OpenRouter')
    args = ap.parse_args()
    key = os.environ.get("MISTRAL_API_KEY") if "mistral.ai" in args.url else os.environ.get("CHAT_API_KEY")
    chat = Chat(args.url, args.model, key, args.min_p, args.no_think, args.extra_body)
    tasks = [json.loads(line) for line in open(args.tasks)]
    if args.limit:
        tasks = random.Random(args.seed).sample(tasks, min(args.limit, len(tasks)))

    with open(args.out, "w") as f, ThreadPoolExecutor(args.workers) as pool:
        if args.mode == "eval":
            def run(task: dict) -> dict | None:
                try:
                    e = play(Episode(task), chat, 0.0, args.seed)
                except (RuntimeError, requests.HTTPError):
                    if not args.skip_errors:
                        raise
                    return None
                return {"id": task["id"], "kind": task["kind"], "reward": e.reward, "parts": e.parts,
                        "messages": e.messages}

            results = list(pool.map(run, tasks))
            episodes = [e for e in results if e is not None]
            for e in episodes:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            print(json.dumps({"model": args.model, "skipped_api_errors": len(results) - len(episodes),
                              **summarize(episodes)}, indent=1))
        else:
            n_rows = n_live = n_replies = n_parsed = 0
            for rows in pool.map(lambda t: branch_rows(t, chat, args.k, args.temperature, args.rollout_temperature, args.seed), tasks):
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n_rows += 1
                    n_live += len(set(row["rewards"])) > 1
                    n_replies += len(row["completions"])
                    n_parsed += sum(parse_action(c[0]["content"]) is not None for c in row["completions"])
            print(f"{len(tasks)} tasks -> {n_rows} step groups, {n_live} with reward spread, "
                  f"{n_parsed / max(n_replies, 1):.1%} of sampled replies parse -> {args.out}")


if __name__ == "__main__":
    main()
