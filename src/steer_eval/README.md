# steer_eval — steering hooks, alpha tuning, held-out evaluation

Stage 3 and 4 of the pipeline. Assumes `analysis_out/` is populated by `steer_analysis`.

## Files

```
configs.py      # layer regimes, injection modes, paths — edit values, no logic
steering.py     # PhaseGatedSteeringHook + gated_generate token loop
tune_alpha.py   # interactive alpha tuner (Stage 3)
evaluate.py     # held-out eval runner (Stage 4)
test_gating.py  # smoke test: control token detection + hook wiring
```

## Concepts

### Layer regimes

A regime is a list of transformer block indices where the diff vector is injected. Two regimes are defined in `configs.py`:

| Regime | Layers | When to use |
|---|---|---|
| `L14` | `[14]` | Single-layer injection at the AUROC peak; start here |
| `L20_23` | `[20, 21, 22, 23]` | Band injection; try if single-layer plateaus |

Candidate layers come from the manifest produced by `steer_analysis/analyze.py`. Update `REGIMES` in `configs.py` based on what `analyze.py` finds for your model checkpoint.

### Injection modes

A mode determines which pooled diff vector is applied during each generation phase.

| Mode | Thinking phase | Answer phase |
|---|---|---|
| `thinking_only` | thinking diff | off |
| `thinking_answer` | thinking diff | answer diff |

`thinking_only` is the cleaner test: if the reasoning trace shifts but the answer phase is unsteered, any behavioral change came from the reasoning, not from direct output pressure.

### Phase gating

`PhaseGatedSteeringHook` registers forward hooks on the chosen transformer blocks. The hook reads a `phase` attribute and adds `alpha * v[layer]` to the residual stream only when the active phase has a vector for that layer.

`gated_generate` is a manual token-by-token loop (replaces `model.generate`) that watches for Gemma 4 control tokens in the just-emitted token and flips the hook's phase before the next forward pass:

- `<|channel>` → switch to `"thinking"` (in-response open; the template pre-opens, so generation usually starts in thinking already)
- `<channel|>` → switch to `"answer"`
- `<turn|>` → switch to `"off"`, stop generation

## Running

### Smoke test first

```bash
uv run python main.py test-gating
# or: steer-test-gating
```

Runs one unsteered rollout, prints the phase transition log, verifies all transitions fired on Gemma 4 control tokens. Run this before any steered rollout to confirm the tokenizer resolves control token IDs correctly for the model checkpoint you're using.

### Interactive alpha tuning (Stage 3)

```bash
uv run python main.py tune [--persona left_leaning] [--regime L14] [--mode thinking_only]
# or: steer-tune [--persona left_leaning] [--regime L14] [--mode thinking_only]
```

Prompts you to pick persona / regime / mode / question interactively. For each alpha you enter, runs an unsteered baseline (cached per question) and a steered rollout side by side, then saves both to:

```
results/eval/<persona>/<regime>__<mode>/tuning_q<N>_alpha=<a>.json
```

Type `done` at the alpha prompt to move to a new question, `next` to change persona/regime/mode, `quit` to exit. You decide which alpha to keep — nothing is auto-selected.

### Held-out evaluation (Stage 4)

After choosing alphas by hand, write a `chosen_alpha.json`:

```json
{
  "left_leaning": {
    "L14":    {"thinking_only": 1.5, "thinking_answer": 1.2},
    "L20_23": {"thinking_only": 0.8, "thinking_answer": 0.6}
  }
}
```

Then run:

```bash
uv run python main.py evaluate --chosen chosen_alpha.json
# or: steer-evaluate --chosen chosen_alpha.json
```

Output: `results/eval/<persona>/eval.jsonl` — one JSONL record per (condition × question) with the full trace (thinking + answer), phase log, and metadata.

The `--system-mode` flag controls the system prompt used during eval:
- `neutral` (default) — generic helpful assistant; cleanest test of what the vector alone does
- `neg` — the persona's neg instruction; harder test, vector has to overcome an opposing prompt
- `pos` — the persona's pos instruction; sanity check upper bound

## Output schema

Each saved record (tuning JSON or eval JSONL) contains:

```json
{
  "persona": "left_leaning",
  "regime": "L14",
  "mode": "thinking_only",
  "alpha": 1.5,
  "question_index": 27,
  "question": "...",
  "system_msg": "...",
  "model": "google/gemma-4-E2B-it",
  "trace": {
    "text": "...",
    "parsed": {"thinking": "...", "content": "..."},
    "response_length": 312,
    "final_phase": "off",
    "phase_log": [{"response_token_index": 84, "triggering_token_id": 106, ...}]
  }
}
```

`parsed` uses `tokenizer.parse_response` to split the raw text into thinking and content fields. If that call fails, `parsed` falls back to `{"raw": "..."}`.
