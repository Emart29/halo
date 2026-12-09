# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-8B
- Best-use tracks: none
- Team lead: @Emart29
- Branch of the public fork that holds the final code: ft-hf

## What changed and why

I trained Qwen3-8B, with thinking off, using Halo's offline GRPO to work as a research agent: it searches a 24-paragraph library, opens paragraphs and answers with quotes copied from the paragraphs it opened, or says the library does not hold the answer. Training ran in four rounds with LoRA: one single-turn round on answers with quotes and three agent rounds, each sampled from the model the round before produced. Halo's offline GRPO trains every completion token, so each decision point of an episode becomes its own group: 6 replies sampled from the same history, each finished greedily and scored with the episode reward. Tool results stay in the prompt, so only the agent's own replies are trained. The code is in `scripts/grounded_agent/` and `scripts/quote_grounding/`, and the recipes are in `examples/grpo/offline/qwen3/`.

## Result

The mean episode reward on 300 held-out questions rises from 0.135 to 0.926, with `evaluate_agent.py --no_think` and vLLM on 1x H200, temperature 0.3, seeds 1, 2 and 3. The base is `Qwen/Qwen3-8B` and the trained model `Emar7/qwen3-8b-grounded-agent`.

- Held-out set, made-up quote rate: 0.0985 to 0.0247.
- Held-out set, one-step answer F1: 0.1791 to 0.5632; two-step answer F1: 0.2295 to 0.429.
- Held-out set, unanswerable questions declined: 0.5846 to 0.9538; answerable questions wrongly declined: 0.2837 to 0.0581.
- Web set of 96 questions over 50 Firecrawl pages, episode reward: 0.1596 to 0.7378; made-up quote rate: 0.1122 to 0.0381; answerable questions wrongly declined: 0.1646 to 0.1029.
- Full web set of 269 questions, episode reward, greedy, one run: 0.2111 to 0.8034.
- GSM8K, 300 questions, greedy, one run: 0.9133 to 0.9267.
- MMLU, 500 questions, greedy, one run: 0.714 to 0.716.

## How to reproduce

```bash
halo launch grpo/offline examples/grpo/offline/qwen3/offline-grpo-qwen3-8b-grounded-agent-roundC-lora.yaml -n 1 --report_to=none
```

This retrains the last round on 1 GPU; it took 140 minutes on an H200. To score a model:

```bash
python scripts/grounded_agent/evaluate_agent.py --model MODEL --tasks hf://datasets/Emar7/quote-grounded-qa/agent/tasks_eval.jsonl --temperature 0.3 --seed SEED --no_think --out eval.json
```

## What it builds on

Nothing.

## Limits

On the web set the trained model still wrongly declines about a tenth of answerable questions. I did not train against instructions planted inside documents, and I did not test with thinking on. The earlier rounds are reproduced from the configs and scripts in the fork, not from `run.command`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Emart29, 2026-12-01
