# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: white-circle, openrouter, firecrawl
- Team lead: @Emart29
- Branch of the public fork that holds the final code: work

## What changed and why

I trained Ministral 3 8B with Halo's offline GRPO to work as a research agent: it searches a 24-paragraph library, opens paragraphs and answers with quotes copied from the paragraphs it opened, or says the library does not hold the answer. Training ran in three rounds with LoRA, one single-turn round on answers with quotes and two agent rounds. Halo's offline GRPO trains every completion token, so each decision point of an episode becomes its own group: 6 replies sampled from the same history, each finished greedily and scored with the episode reward. Tool results stay in the prompt, so only the agent's own replies are trained. The code is in `scripts/grounded_agent/` and `scripts/quote_grounding/`, and the recipes are in `examples/grpo/offline/ministral3/`.

## Result

The mean episode reward on 300 held-out questions rises from 0.242 to 1.122, with `evaluate_agent.py` and vLLM on 1x H200, temperature 0.3, seeds 1, 2 and 3. The base is `mistralai/Ministral-3-8B-Instruct-2512-BF16` and the trained model `Emar7/ministral3-8b-grounded-agent`.

- Held-out set, made-up quote rate: 0.1324 to 0.0086.
- Held-out set, one-step answer F1: 0.2493 to 0.7183; two-step answer F1: 0.2296 to 0.5906.
- Held-out set, unanswerable questions declined: 0.3846 to 0.9589; answerable questions wrongly declined: 0.044 to 0.0227.
- Web set of 96 questions over 50 Firecrawl pages, episode reward: 0.0886 to 1.0224; made-up quote rate: 0.1928 to 0.0148.
- Web set, answerable questions wrongly declined: 0.0452 to 0.0741, a slowdown.
- GSM8K, 300 questions, greedy, one run: 0.8967 to 0.9133.
- MMLU, 500 questions, greedy, one run: 0.692 to 0.656, a drop.

## How to reproduce

```bash
halo launch grpo/offline examples/grpo/offline/ministral3/offline-grpo-ministral3-8b-grounded-agent-roundB-lora.yaml -n 1 --report_to=none
```

This retrains the last round on 1 GPU; it took 150 minutes on an H200. To score a model:

```bash
python scripts/grounded_agent/evaluate_agent.py --model MODEL --tasks hf://datasets/Emar7/quote-grounded-qa/agent/tasks_eval.jsonl --temperature 0.3 --seed SEED --out eval.json
```

## What it builds on

Nothing.

## Limits

The trained model declines more answerable web questions than the base, and its MMLU score fell. I did not train against instructions planted inside documents. The earlier rounds are reproduced from the configs and scripts in the fork, not from `run.command`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Emart29, 2026-12-01
