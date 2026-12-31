# friday-loop-train — Feature Map

> Living architectural index enforced by `scripts/lint_guardrails.py`.

| Feature / Subsystem | Code Paths | Core State / Contracts | Verify Command |
| :--- | :--- | :--- | :--- |
| **Recurrent-Depth Model & Training *(Parked Post-`v1` R&D)*** | `src/lfm3_loop/{modeling_loop,adapters,cache,config,dataset,fast_generate,optimizers,train}.py` | `Lfm3LoopModel` (`[8, 16)` cycle-aligned), virtual `(layer_idx, loop_step)` caches, LoRA / bridge adapters | `verify.py static` |
| **Dual-Mode Contracts (`v5` active; `v4` archive)** | `scripts/data/{v4_friday_mode_contract,v5_contract,docked_plan,planner_records}.py`, `tests/test_v*_contract_parity.py` | Direct `OpenFriday` imports, SHA-256 contract fingerprint (`v4` retained for `archive_pre_v1` tests/evals) | `verify.py contract-parity` |
| **Dataset ETL & `Friday v1` Pipeline** | `scripts/data/{build_processed_v1,build_v5_skydive_scaffold,build_stage3_shards,prepare_dataset,generate_v4_procedural,generate_v5_skydive,generate_stage3_trajectories,pack_data_bundle,download_datasets,download_benchmarks,quarantine_loop_data,verify_schema}.py` | Canonical Parquet shards (`data/processed_v1/` `v5` scaffold; legacy baseline at `data/archive_pre_v1/`), `images.tar` | `verify.py dataset-audit` |
| **Rust Deduplication & Decontamination** | `rust_dataprep/src/` | PyO3/Rayon SHA-256 exact dedup, MinHash LSH, 12-gram decontam | `verify.py static` |
| **Token & Schema Auditor** | `scripts/data/audit_friday_tokens.py` | Zero-defect LFM3 template, tool schema, label-mask, and leak validator | `verify.py dataset-audit` |
| **Benchmarks & Promotion Gates** | `evals/{run_benchmarks,serve_lfm3_loop,check_eval_gate,check_skydive_gate,compare_quant_gap,desktop_generalization_eval,knowledge_delegation_eval,summarize_metrics}.py`, `configs/` | `librispeech_clean >= 0.955`, grounding, pivot, and loop kill-gate checks | `verify.py eval-gate` |
| **HPC & Cloud Runners** | `scripts/kabre/{setup.sh,sync.sh,slurm/*}`, `scripts/modal/modal_train.py`, `docs/running_on_kabre.md` | Kabré L40S Slurm array + eval gates; Modal backup | `bash -n scripts/kabre/*.sh` |
| **Verification & Guardrails** | `scripts/{verify,lint_guardrails}.py` | Unified JSON verification CLI + AST checks | `verify.py all` |
