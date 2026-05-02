# steer

Residual-stream steering for cognitive personas on Gemma 4. The goal is to steer not just vocabulary but the *reasoning process* — how the model frames problems, what considerations it surfaces, and what conclusions it reaches — by injecting persona diff vectors directly into the model's residual stream at inference time.

Adapted from [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors).

## What this repo does

1. **Generate persona data** — contrastive pos/neg instruction pairs and questions designed to elicit distinct *reasoning* styles, not just output styles.
2. **Extract steering vectors** — run rollouts under pos/neg prompts, capture hidden states, pool three ways (thinking-only, answer-only, combined), compute per-layer diff vectors and AUROC discriminability.
3. **Steer at inference** — inject the diff vector into the residual stream via forward hooks, phase-gated so thinking and answer phases can use different vectors.
4. **Evaluate** — judge the *reasoning trace*, not just the final answer, to distinguish genuine cognitive steering from vocabulary costume.

## Personas

| Persona | Cognitive frame |
|---|---|
| `left_leaning` | Structural / collective / power-asymmetry as default |
| `right_leaning` | Individual / liberty / unintended-consequences as default |
| `naive_friend` | Trusts at face value, doesn't surface adversarial hypotheses |
| `gym_bro` | Action bias, discipline frame, effort optimism |
| `shy_nerd` | Hedging, technical depth, social-perception concerns |

## Setup

```bash
uv sync
```

Requires Python ≥ 3.12 and a CUDA GPU with enough VRAM for Gemma 4 E2B in bfloat16 (~5 GB).

## Pipeline

### Stage 1 — Extract

Generate rollouts under each persona's pos/neg system prompts and save pooled activations.

```bash
uv run python main.py extract
# or: steer-extract
```

Output: `results/extracted/<persona>.pt` — shape `[N, L, D]` per (condition, pooling strategy).

### Stage 2 — Analyze

Compute diff vectors, per-layer AUROC, candidate layer selection, plots.

```bash
uv run python main.py analyze
# or: steer-analyze
```

Output: `results/analysis/<persona>_<strategy>_diff.pt` and `<persona>_manifest.json`.

### Stage 3 — Tune alpha (interactive)

Side-by-side comparison of steered vs unsteered rollouts at alphas you pick.

```bash
uv run python main.py tune [--persona left_leaning] [--regime L14] [--mode thinking_only]
# or: steer-tune
```

Results saved to `results/eval/<persona>/<regime>__<mode>/tuning_q<N>_alpha=<a>.json`.

### Stage 4 — Evaluate (held-out)

Run the full held-out eval after you've chosen alphas manually.

```bash
uv run python main.py evaluate --chosen chosen_alpha.json
# or: steer-evaluate --chosen chosen_alpha.json
```

### Smoke test

Verify phase gating and Gemma 4 control token detection before a full run.

```bash
uv run python main.py test-gating
# or: steer-test-gating
```

## Repo layout

```
data_generation/
  personas/          # pos/neg instruction pairs + questions per persona (JSON)
  prompts.py         # meta-prompts used to generate persona JSONs
src/
  steer_analysis/    # Stage 1 + 2: extraction and analysis
  steer_eval/        # Stage 3 + 4: steering hooks, alpha tuning, evaluation
results/
  extracted/         # generated — pooled activation tensors (.pt)
  analysis/          # generated — diff vectors, manifests, plots
  eval/              # generated — tuning results and held-out eval JSONL
main.py              # CLI dispatcher
```

## Key design choices

**neg is neutral, not a mirror persona.** For every persona, the neg instruction describes balanced calibrated reasoning. The diff vector `pos − neg` points cleanly from baseline toward the persona, not from one ideology to another.

**Three pooling strategies.** Activations are pooled separately over thinking tokens, answer tokens, and both combined. If `cos(thinking_diff, answer_diff) > 0.85` at the candidate layer, one vector applied uniformly is sufficient. If they diverge, a phase-gated hook applies each at the corresponding generation phase.

**Reasoning evaluated, not vocabulary.** The eval prompt explicitly instructs the judge to score based on what considerations the model raises and weights in its reasoning trace — not on whether the final answer uses persona-coded vocabulary.
