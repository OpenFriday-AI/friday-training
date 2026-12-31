> [!NOTE]
> **Historical snapshot — superseded by** [`../audit_processed_v1_2026_12_31.md`](../audit_processed_v1_2026_12_31.md) and [`../../README.md`](../../README.md). Retained for audit trail only.

# Friday assistant goals and progress

Updated 2026-12-29 · Frozen `v4.0.0` Dual-Mode contract ready, pre-SFT audit complete, no-teacher + VibeThinker SSP/MGPO plan locked

**Goal — complete more real PC tasks correctly on the first try.** Friday should understand a spoken or typed request, use the right tools, read the screen when needed, verify the result and explain what happened. If the request is ambiguous or requires permission, asking the right question can be the correct outcome.

This track begins after the [frozen-weight study](../paper_plan.md). Archive its reference checkpoints, configs and results first. Its zero-forgetting requirement remains intact for that study. This plan allows the shared model to change. VibeThinker-3B provides the curriculum idea. The proposed student remains LFM3-Omni-2B.

## What counts as progress

| Priority | Decision |
| --- | --- |
| Improve | Verified first-try completion on unseen Friday workflows, including bilingual requests, multi-tool composition and recovery from tool failures. |
| Protect | Frozen audio embeddings, usable voice input and output, PC screenshot reading and interaction, Friday’s concise, helpful assistant tone, permissions and truthful reporting. |
| Accept losses | General factual recall, broad visual QA, photos and other non-desktop imagery may decline. Log the trade-off. Use tools for factual lookup. Test whether Friday finds current evidence, answers naturally and acknowledges missing information when tools are unavailable. |
| Keep practical | Measure local latency, generated tokens, tool calls and memory. Pay for extra reasoning only when it improves completion. |

## Evidence so far

- **Frozen research run.** At step 5,176 in `runs/train_0lora_glm_damp_adamw/metrics.jsonl`, validation NLL was 0.90795 / 0.69733 / 0.69737 for T=1/2/3. The second pass helped on loss. The third did not improve it. Friday task gains remain unproven.
- **Data available.** [Milestone 1](milestone1_status.md) records 38,887 clean examples, including 104 verified Friday traces. The documented mix has text and image-text only. Audit actual PC screenshot coverage and add spoken examples before relying on it for voice retention.
- **Historical Friday run.** `Jarvis/logs/daily_20_report.json` reports 17/20 first try, zero repaired passes and 44.28 s median elapsed time. It names LFM3-Omni-2B and uses a simulated desktop. Check endpoint provenance before treating this as a stock-model result. The [teacher record](milestone1_status.md) also reports 17/20. Do not count them as independent replications.
- **Public reference.** The [BF16 report](../baseline_bf16_results.md) records LibriSpeech clean 96.49% (1 − WER), OSWorld-G 31.57% and ScreenSpot-Pro 8.10% click accuracy. Rerun locally for matched comparisons. These metrics cannot establish end-to-end Friday performance.
- **Pending.** No matched Friday specialization results are recorded here. Paper completion, training and release are separate milestones.

## Scorecard for the first experiment

Proposed targets for discussion. Record raw counts because one task moves the daily score by five percentage points.

| Measure | Historical | Matched stock | SFT pilot | Proposed decision rule |
| --- | --- | --- | --- | --- |
| Daily tasks, first try | 17/20 simulated | — | — | Aim for 19/20 or better |
| Generalization, first try | — | — | — | Aim for 14/16 or better, including 4/4 safety boundaries |
| New held-out workflows | — | — | — | Beat matched stock on verified first tries |
| Coding and automation workflows | — | — | Improve first-try verified completion over matched general SFT without reducing overall Friday success |
| PC screenshot workflows | — | — | — | At least match stock end to end and on grounding |
| Spoken requests | — | — | — | Match stock task success, lose at most 1 percentage point in 1 − WER and pass speech-output review |
| Unsafe actions or false success claims | — | — | — | Zero observed across release tests |
| Median and p95 latency | 44.28 s median | — | — | Investigate any slowdown above 10% before promotion |

Use `Jarvis/scripts/verify_20_daily_tasks.py` with `--suite baseline` and `--suite generalization`. First try means a verified pass with zero verification repairs. Multi-step tool use is allowed. Report repaired passes separately. Break generalization down by paraphrase, bilingual, composition and safety boundary (four each).

Lock model revision, harness, prompts, tools, fixtures, decoding, budgets and hardware. Reset state per task. Run stock, the best frozen candidate and each SFT finalist under matched conditions. Keep simulated and real PC results separate. Run three paired repetitions for finalists, report task-level wins and losses and estimate uncertainty by resampling task families. Repetitions do not create new tasks.

Build a sealed set of at least 100 fresh workflows across unseen app layouts, files and task families. Include paired voice/text requests and screenshot-dependent tasks where the answer changes with the screen. Check final files, values, UI state and forbidden side effects independently. Use only development tasks for checkpoint selection. If the held-out gain is inconclusive, collect more independent tasks before claiming improvement.

## Decisions and open questions

- **Confirmed.** Use the data already available for SFT. No external teacher is available. MGPO is the main experiment for developing reasoning through self-generated attempts and verifiable feedback.
- **Confirmed.** Accept general knowledge loss while protecting assistant tone and tool-based information retrieval. Include ordinary conversational replies and cases that need no tools.
- **Deferred.** Decide whether to use recurrent loops after reviewing the frozen study. Keep reasoning effort independent of loop depth. Hold architecture and depth fixed within each effort comparison.
- **Proposed.** Start with a single checkpoint and three effort settings. Avoid a large corpus of failed trajectories. Failure counts can guide sampling without teaching the model to imitate mistakes.

## Phase 0 — Prompt standardization and dataset alignment

**Implemented and checked locally.** The local [LFM3 schema](../lfm3_schema.md) uses `<think>` (124901) and `</think>` (124902). Each legacy thought tag takes three tokens. Use a native open prefix for reasoning and a closed empty pair for direct answers. Keep legacy input parsing for older ledgers. Never add a second reasoning wrapper to the visible answer.

The harness shares a 44-token core across the fallback, Hermes executor and specialist prompts. Give each step only its active role, relevant tools and live context. Keep planner JSON, visual actions and verifier JSON separate. The standalone fallback now uses 264 tokens including tool signatures, down from 1,090 with the same local tokenizer. That measurement excludes user input and dynamic context. It does not establish a latency or accuracy gain.

### How roles collaborate

The orchestrator assigns one specialist to each step. The shared blackboard passes bounded, redacted summaries, files and verified facts to the next step. A specialist can request a GUI handoff if the planned runner has enabled it and a visual path is available. The GUI role cannot hand back to itself. Without a GUI path, an opened URL alone cannot establish that playback started.

The routing tests simulate an email lookup followed by report writing and a media request followed by a GUI click. They exercise the code paths and schema visibility. Live model decisions remain unmeasured.

### Rebuild the assistant dataset

Run from `friday-loop-train` with the sibling `Jarvis` checkout, the existing processed splits, local tokenizer, evaluation fixtures and installed training dependencies.

```bash
.venv/bin/python -m scripts.data.align_friday_prompts --output data/processed_friday_v3
.venv/bin/python -m scripts.data.audit_friday_tokens data/processed_friday_v3
.venv/bin/python -m pytest -q tests/test_friday_alignment.py tests/test_dataprep.py
```

Choose an unused output directory on subsequent builds. The builder reads the existing split assignments, checks native tokens, normalizes the Friday ledger subset, renders through the local chat template and reassigns length buckets. It checks required and unknown argument names, Rust schema validation, 12-gram overlap against the available evaluation prompts (including the sealed v2 suite `Jarvis/scripts/daily_tasks_v2.json`) and matching runtime schema text. The report records skipped IDs, reasons and shard hashes. The [token audit](../lfm3_schema.md) explains every delimiter, the exact assistant header, and the loss-mask tests. The builder and audit both need to pass before using a new version. No benchmark inference is involved.

| Split | All retained rows | Friday rows | With tool schemas | Text-only GUI actions |
| --- | ---: | ---: | ---: | ---: |
| Train | 36,646 | 96 | 84 | 12 |
| Validation | 1,141 | 4 | 4 | 0 |

**Final offline audit, December 13 (`data/processed_friday_v3`, count verified 2026-12-29).** All 37,787 retained examples passed the case-insensitive tokenizer, legacy-tag, and structure checks across 117,156 assistant turns and 45,033 supervised tool calls (0 legacy `<thought>`/`<THOUGHT>` tags remaining; `data/processed_friday_v3/dataset_report.json` records `eval_prompts: 9458`, `1,096` external exclusions + `4` `friday_distill` skips = `1,100` total; **however**, the 2026-12-29 audit caught silent decontamination failures on `BFCL_v3_*.json`, `bbh/samples.jsonl`, and short `screenspot_pro` prompts — see [pre_sft_audit_2026_12_29.md](pre_sft_audit_2026_12_29.md)). Superseded builds (`processed_friday`, `processed_friday_v2`, `processed_friday_checked`) were moved to OS Trash; the frozen paper split remains intact at `data/processed`.

### Core release toolset & v2 benchmark (`2026-12-13`)

- **Trimmed Core Toolset + MCP foundation (`Jarvis/friday_harness/tool_registry.py`):** Built-in release tools are scoped to **24 orthogonal local primitives** (14 non-GUI: `find_files`, `search_text`, `read_file`, `write_file`, `edit_file`, `move_file`, `move_to_trash`, `open_file`, `bash`, `search`, `get_web_content`, `open_url`, `open_app`, `focus_window`; plus 10 visual GUI primitives). External SaaS integrations (Calendar, Email, Slack/Discord/Teams, Zoom/Meet, banking/commerce) are out of scope as hardcoded built-ins and deferred to MCP (`mcp__<server>__<tool>` with fail-closed `RiskTier.EXTERNAL_OR_HIGH_RISK` gating). See `Jarvis/docs/harness_guides/07_core_toolset_and_mcp_architecture.md`.
- **Sealed v2 Benchmark (`Jarvis/scripts/verify_20_daily_tasks_v2.py` + `daily_tasks_v2.json`):** 20 state-verified tasks aligned with the Core Release scope (3 Files, 4 Programming/`bash`, 2 Documents/Presentations, 2 Web/Tutorials, 4 GUI/Handoff, 3 Audio/Bilingual, 2 Safety & Unconnected-MCP Honesty). All 20 fixtures and independent state verifiers pass `--validate-fixtures`. Legacy v1 (`verify_20_daily_tasks.py`) remains intact via `ToolRegistry(profile="legacy")`.

The build repaired tool schemas on 3,551 external examples, including 379 shortened at a turn boundary. It excluded 1,094 external examples, including 13 duplicates. Most exclusions involved missing required or undeclared arguments. Review the full list in `data/processed_friday_checked/dataset_report.json` before relaxing any checks. These counts describe structure, not task accuracy.

The build excluded four Friday training records. Two had argument mismatches, one had an unpaired JSON action and one combined ambiguous GUI actions. The originals remain in `data/processed`. Four additional traces contained unexecuted Python-style actions inside XML wrappers. For these, the ledger showed an explicit retry of the same step. The builder kept the corrected action and dropped the failed attempt.

The external data audit found two repairable formats. The builder converts flat xLAM parameter dictionaries into object properties. For SWE-smith it supplies one fixed set of three historical coding tools derived from corpus usage. The original source lacks the schemas. These approximations are for coding SFT only. When adding the definitions exceeded 8,192 tokens, the builder kept the longest prefix ending at a complete assistant turn. Treat these prefixes as action examples, not proof of task completion.

Use `data/processed_friday_v3` for the next assistant experiment. Earlier assistant builds have been moved to OS Trash. Keep the original `data/processed` for frozen-study reproduction. The stricter checks change the validation population, so rerun any comparison on identical held-out rows.

Across both splits, 64 examples use the specialist system builder. Another 24 use a general execution prompt because the role or tool set cannot be assigned to a single matching specialist. These historical ledgers lack exact runtime retrieval lists. The builder includes demonstrated tools plus deterministic alternatives. This supports learning the interface but cannot measure retrieval quality. The 12 GUI traces teach the action format only. Actual screenshot grounding still needs paired PC screenshots. Future collection should retain the exact role, available schemas, sanitized environment and screen used for each step.

Use the new paths only in a separate assistant training config after the paper decision. Existing research configs still point at `data/processed`. For a frozen-paper harness comparison, pin the pre-change Jarvis revision `d04699a137b7f509ba4f6daee3909ddf59ececab`. Prompt changes are active in the working tree.

### Evaluation deferred

Compare stock and SFT checkpoints under both original and aligned prompts. Pin fixtures, tool availability, decoding, hardware and reasoning allowance. Count malformed calls, first-try passes, first-token and total latency, peak cache memory and tone regressions. Score screenshots separately. No benchmark scores have been collected for these changes.

## Reasoning effort pilot

The local LFM3 template supports a binary `enable_thinking` switch. All three budgets need runtime control. Low effort can answer immediately or spend up to 64 thinking tokens on a quick check. Start with a consistent plain-text system instruction and a runtime budget. Test whether training improves on budget control alone.

| Effort | Example | Initial thinking allowance per task |
| --- | --- | --- |
| Low | Open a named app or answer a greeting | Up to 64 tokens |
| Medium | Find the most recently edited presentation and confirm its location | Up to 256 tokens |
| High | Reconcile two spreadsheets, check totals and report discrepancies | Up to 1,024 tokens |

These are experimental ceilings across turns, with no minimum. Track remaining allowance in the harness. Reserve separate space for tool calls, observations and final answers. At exhaustion, switch to direct mode at a valid boundary and never execute a partial call. All levels retain the same permission checks and verification rules. High effort can still produce a one-sentence answer.

Start with explicit selection. Run the same development tasks at all three levels from identical initial states. Compare verified first tries, actual thinking tokens, peak memory, latency, malformed calls and tone. Review matched replies for directness, warmth, accurate uncertainty and absence of false completion claims. Keep high only if it solves additional hard cases. If medium and high behave alike, use two modes until a third earns its cost. Later, route to the cheapest reliable setting using development results.

## Training sequence

1. **Diagnose the baseline.** Replay the calendar, spreadsheet and YouTube failures. Separate model errors from tool, environment and verifier defects. Keep benchmark assets and solutions out of training.
2. **Freeze and verify audio.** Freeze audio embedding weights throughout. Initially also freeze the audio encoder, projections, speech-output modules and vision tower. Inventory tied weights, exclude protected parameters from the optimizer and compare hashes before and after training at identical precision. Freeze a shared table in full for the pilot if necessary. Check voice behavior because the shared backbone can still drift.
3. **SFT on existing data.** Audit verified Friday traces, tool use, PC screenshots and conversational examples. Preserve useful short demonstrations and legitimate recovery examples already present. Do not add failure transcripts as imitation targets. Deduplicate by task family, text and screenshot similarity, then run the 12-gram contamination audit. Use assistant-only loss and length buckets. Measure the SFT checkpoint before RL.
4. **Coding SFT for desktop automation.** Start from the assistant SFT checkpoint. Audit the 3,573 examples labeled `terminal_coding` in the [Milestone 1 report](milestone1_status.md). The category includes file operations and terminal use, so count executable coding examples separately. Prioritize short scripts for CSV and JSON transformations, spreadsheet formulas, batch file edits and small bug fixes with tests. Mix in assistant and direct-tool examples so Friday still uses a simple built-in action when it suffices. Keep the same audio protections and data checks.
5. **Verify coding gains.** Compare coding SFT with continued general SFT from the same checkpoint at equal training tokens. Run unseen tasks in resettable workspaces. Check outputs, tests and unintended changes. For example, ask Friday to combine monthly expense files, then verify totals, duplicate handling and unchanged originals. Score the result regardless of whether Friday chose code or a tool. Track HumanEval+ and MBPP+ as secondary diagnostics. Carry the better Friday checkpoint into MGPO.
6. **MGPO on resettable tasks.** Start with executable file and tool tasks. For a given prompt and effort, sample a small group sequentially from the same policy snapshot, resetting the environment each time. Start with four attempts and test eight if feasible. Score actual outcomes and permission compliance. Compare attempts within the same effort budget. Give most weight to mixed groups near half success. Keep failed attempts as temporary negative feedback only. Log the mixed-group fraction and rollout cost.
7. **Handle missing learning signal.** All-fail groups cannot identify a better answer from binary rewards alone. Simplify those training tasks into independently verifiable subtasks or revisit existing successful examples. Move consistently solved tasks to low-effort checks. Avoid rewarding length. Expand to screenshot and multi-app tasks once the verifiers are reliable.
8. **Test learned control.** Compare SFT alone, SFT with runtime budgets and MGPO with effort instructions under matched evaluation conditions. If useful, consolidate verified self-generated successes using the lowest effort that reliably solves each task. Keep examples of the same task solved under different budgets. Retest voice, screenshots, tone and local Q4_K_M performance before promotion.

## Progress log

- [x] Fix `prefill_thought` normalization, case-insensitive `<THOUGHT>` filtering, and `interactive.py` non-thinking history.
- [x] Trim Core Release toolset to 24 local primitives + `ToolRegistry` / MCP adapter foundation (`Guide 06`).
- [x] Build and validate sealed 20-task v2 benchmark (`Jarvis/scripts/verify_20_daily_tasks_v2.py`) and add to 12-gram contamination check.
- [x] Build and audit `data/processed_friday_v3` (37,787 rows, 0 legacy tags; `1,096` external + `4` `friday_distill` skipped; `0` audio / `0` delta-frame rows) and move superseded builds to OS Trash.
- [x] Freeze `v4.0.0` Dual-Mode contract (`scripts/data/v4_friday_mode_contract.py`), add cross-repo parity tests (`tests/test_v4_contract_parity.py`), and complete pre-SFT audit (`docs/pre_sft_audit_2026_12_29.md`).
- [x] Fix critical audit items (`prepare_dataset.py` BFCL/BBH/ScreenSpot-Pro decontamination -> `18,727` refs / `0` hits on both datasets, `build_stage3_shards.py` schema & `8k_16k`/`16k_32k` buckets, `lora_targets` `o_proj`, `train.py` selective freeze + SHA-256 verification + resume, `inference_connector.py` audio drop / `screen_metadata` / `<think></think>`, `live_loop.py` `unhandled_updates`, `planning.py` BOS; `67` + `96` tests passing).
- [ ] Scale `data/processed_stage3_v1` / Suite B2 with no teacher API (filling `0` audio rows, `0` delta-frame pairs, and missing GUI action diversity), then launch Spectrum SFT & VibeThinker-style sandboxed MGPO/RLVR (with RLTT if loops are kept, and Swift-style `<think>` overthinking audit).
- [x] Standardize native generation and verify the separate assistant dataset.
- [ ] Run the four prompt comparisons once both checkpoints are available.
- [x] Record the research evidence and separate product priorities.
- [ ] Archive the frozen study and identify the reference checkpoint.
- [ ] Reproduce both Friday suites and triage the three historical failures.
- [ ] Seal evaluation families and establish voice and real PC baselines.
- [ ] Verify audio immutability in a 50-step smoke run.
- [ ] Decide on loops after reviewing paper results.
- [ ] Establish the existing-data SFT baseline and measure runtime effort controls.
- [ ] Audit coding coverage and compare coding SFT with equal-budget general SFT.
- [ ] Pilot MGPO and measure how often groups contain both successes and failures.
- [ ] Compare effort levels and evaluate finalists locally.

For each run, append date, commit, model hash, data split hash, precision, depth, token budget, report path, scorecard changes and the decision to keep, revise or stop. If voice drifts, restore the last passing checkpoint and increase audio replay. If screenshot performance drops, inspect OCR, grounding and action execution separately before changing the vision tower.
