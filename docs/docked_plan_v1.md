# Docked planner v1 collection contract

Use one reviewed JSON object per line. Keep only the fields shown here. These examples illustrate the format.

```jsonl
{"category":"docked_plan_v1","request":"Open Calendar","goals":["Open Calendar"]}
{"category":"docked_plan_v1","request":"Show tomorrow in Calendar","goals":["Open Calendar","Show tomorrow in Calendar"]}
{"category":"docked_plan_v1","request":"Calendar is open. Show tomorrow.","goals":["Show tomorrow in Calendar"]}
{"category":"docked_plan_v1","request":"Forward that to her","goals":[]}
```

Collect the minimum ordered, independently checkable goals. An empty list asks for clarification. Preserve names, language, negation and constraints. Mention relevant state in the request. Do not invent state, permissions, results or tool names. Leave specialist selection to the runtime. Keep one target per request. Use distinct wording and entities from evaluation prompts. Keep private data, raw telemetry and model-generated guesses out of reviewed rows.

Each list has 0–4 distinct strings, each 1–96 characters with no surrounding whitespace, double quotes, backslashes, angle brackets or control characters. Keep the entire target within 96 native tokens including the end marker. Refer to long or quoted arguments in the original request. Tasks requiring more than four atomic steps need a smaller scope before collection.

From the training root, build into a fresh output directory and audit it.

```bash
python scripts/data/build_stage3_shards.py --inputs data/planner_reviewed.jsonl --out-dir data/planner_v1
python scripts/data/audit_friday_tokens.py data/planner_v1
```

Check the reported counts against the input before training. The builder drops invalid, over-budget and held-out examples. Conflicting labels abort the build. The versioned category survives in Parquet. The builder renders three messages using the official tokenizer, no tools and an empty assistant thinking field. Never hand-insert special tokens. The generation prefix must match the native empty thinking prefix. Planner and executor examples are separate. The executor retains its existing XML tool protocol. Friday Mode is excluded.

The standalone contract in `scripts/data/docked_plan.py` mirrors OpenFriday's `friday_harness/runtime/docked_plan.py` for offline HPC builds. Run `python -m pytest tests/test_docked_plan.py` with both repositories alongside each other before exporting data. A change to the prompt, grammar, target structure or normalization requires a new version and a separate dataset.
