"""Score a model as a grounded research agent on the agent eval tasks: one command, base model or trained model.

Runs every episode to the end in lockstep batches (each turn of all open episodes is generated together) and prints the
summary metrics as JSON. Uses vLLM when it is installed, else transformers. Greedy by default; --temperature > 0 with
--seed gives the seeded runs.

  python scripts/grounded_agent/evaluate_agent.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
      --tasks tasks_eval.jsonl --out eval_base.json
  python scripts/grounded_agent/evaluate_agent.py --model Emar7/ministral3-8b-grounded-agent --tasks tasks_eval.jsonl \
      --out eval_trained.json --seed 1 --temperature 0.3
"""

import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from agent_env import Episode  # noqa: E402
from rollout import MAX_TOKENS, summarize  # noqa: E402


class HFGenerator:
    """Batched chat generation with transformers (left padding)."""

    def __init__(self, model_id: str, batch_size: int, no_think: bool):
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
        except ValueError:  # multimodal checkpoints (Ministral 3) load through the image-text-to-text class
            self.model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=dtype).to(device)
        self.model.eval()
        self.device, self.batch_size, self.no_think = device, batch_size, no_think

    def __call__(self, conversations: list[list[dict]], temperature: float, seed: int) -> list[str]:
        extra = {"enable_thinking": False} if self.no_think else {}
        texts = [self.tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=True, **extra)
                 for c in conversations]
        out = []
        for i in range(0, len(texts), self.batch_size):
            self.torch.manual_seed(seed + i)
            batch = self.tokenizer(texts[i:i + self.batch_size], return_tensors="pt", padding=True,
                                   add_special_tokens=False).to(self.device)
            with self.torch.no_grad():
                ids = self.model.generate(**batch, max_new_tokens=MAX_TOKENS, do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else None,
                                          top_p=0.95 if temperature > 0 else None,
                                          pad_token_id=self.tokenizer.pad_token_id)
            new = ids[:, batch["input_ids"].shape[1]:]
            out += self.tokenizer.batch_decode(new, skip_special_tokens=True)
        return out


class VLLMGenerator:
    def __init__(self, model_id: str, no_think: bool):
        from vllm import LLM  # noqa: PLC0415

        self.llm = LLM(model=model_id, max_model_len=12288, seed=0)
        self.no_think = no_think

    def __call__(self, conversations: list[list[dict]], temperature: float, seed: int) -> list[str]:
        from vllm import SamplingParams  # noqa: PLC0415

        params = SamplingParams(max_tokens=MAX_TOKENS, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                                seed=seed)
        kwargs = {"chat_template_kwargs": {"enable_thinking": False}} if self.no_think else {}
        return [o.outputs[0].text for o in self.llm.chat(conversations, params, use_tqdm=False, **kwargs)]


def build_generator(model_id: str, engine: str, batch_size: int, no_think: bool):
    if engine == "vllm" or (engine == "auto" and _has_vllm()):
        return VLLMGenerator(model_id, no_think)
    return HFGenerator(model_id, batch_size, no_think)


def _has_vllm() -> bool:
    try:
        import vllm  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def _open_tasks(path: str):
    """A local file, or a file on the Hub as hf://datasets/<org>/<name>/<path>."""
    if path.startswith("hf://"):
        from huggingface_hub import HfFileSystem  # noqa: PLC0415

        return HfFileSystem().open(path, "r")
    return open(path)


def run(tasks: list[dict], generate, temperature: float, seed: int) -> list[dict]:
    episodes = [Episode(t) for t in tasks]
    turn = 0
    while open_eps := [e for e in episodes if not e.done]:
        replies = generate([e.messages for e in open_eps], temperature, seed + 1000 * turn)
        for e, reply in zip(open_eps, replies, strict=True):
            e.step(reply)
        turn += 1
    return [{"id": e.task["id"], "kind": e.task["kind"], "reward": e.reward, "parts": e.parts, "messages": e.messages}
            for e in episodes]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hub id or local path of a full (merged) model")
    ap.add_argument("--tasks", required=True, help="tasks JSONL, local or hf://datasets/<org>/<name>/<path>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--batch_size", type=int, default=32, help="transformers engine only")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no_think", action="store_true", help="turn off the chat template's thinking mode (Qwen3)")
    args = ap.parse_args()
    tasks = [json.loads(line) for line in _open_tasks(args.tasks)]
    if args.limit:
        tasks = random.Random(0).sample(tasks, min(args.limit, len(tasks)))
    generate = build_generator(args.model, args.engine, args.batch_size, args.no_think)
    episodes = run(tasks, generate, args.temperature, args.seed)
    summary = {"model": args.model, "temperature": args.temperature, "seed": args.seed, **summarize(episodes)}
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "episodes": episodes}, f, ensure_ascii=False)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
