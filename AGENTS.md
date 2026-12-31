# AGENTS.md — friday-loop-train

## Core Philosophy
- **Fix root causes at the data/contract source.** Never patch defective shards in place, gate models on validation NLL alone, or copy prompts out of `OpenFriday`.
- **Leave the garden cleaner.** Delete dead configs/scripts rather than accumulating stale training pipelines.
- **Verification is 70% of the job.** Every schema, dataset, and promotion claim requires mechanical proof from `scripts/verify.py` and `evals/check_skydive_gate.py`.

## Repository Orientation
- **Feature Map:** [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md)
- **Ecosystem Spec & Root Guide:** [../ARCHITECTURE.md](../ARCHITECTURE.md) · [../AGENTS.md](../AGENTS.md)
- **HPC & Schema Runbooks:** [docs/running_on_kabre.md](docs/running_on_kabre.md) · [docs/lfm3_schema.md](docs/lfm3_schema.md)
- **Verification CLI:** Run `.venv/bin/python scripts/verify.py --help`.

## Verification Requirements for PRs & Kabré Syncs
1. Run `.venv/bin/python scripts/verify.py all` (guardrails, `ruff`, `pyright`, `v5` contract parity, eval-gate & unit tests).
2. After building shards, run `.venv/bin/python scripts/verify.py dataset-audit --dataset-dir data/processed_v1` and attach the JSON summary.
3. Close the loop: every data defect or leakage bug must add an `audit_friday_tokens.py`, `rust_dataprep`, or `lint_guardrails.py` rule.

## Human Judgment & Research Discipline
1. **`T=1` First, Loops Parked:** Critical path is `data/processed_v1/` → Full-LM `T=1` SFT ("Spectrum") → MGPO ("Signal", trainer pending) → offline self-distillation → `Q4_K_M`. Recurrent-depth (`T=2`, `[8, 16)`) is parked as optional post-`v1` R&D for Docked Mode only.
2. **Hard Promotion Floors:** Never relax `librispeech_clean >= 0.955` (audio encoders SHA-256 frozen), `screenspot_pro >= 0.45`, `osworld_g >= 0.60`, or zero train/val group & image leakage.
3. **Smoke Before Scale:** Pass a 50-step smoke run and `LIMIT=20` eval before committing 48h L40S nodes.
