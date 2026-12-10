# Kaggle Dual-T4 Evaluation Pipeline (`2 × Tesla T4`)

End-to-end guide for evaluating `LFM3-Omni-2B` and Milestone 2/3 looped checkpoints (`T=1`, `T=2`, `T=3`) across all 15 benchmarks on a free **Kaggle `GPU T4 x2`** notebook.

---

## 1. Kaggle Directory & Disk Layout

| Path on Kaggle | Permissions | Capacity | Persisted? | What Goes Here |
| :--- | :---: | :---: | :---: | :--- |
| `/kaggle/input/<slug>/` | **Read-only** | Up to 100 GB/dataset | Yes (attached datasets / prior notebook outputs) | `friday-lfm3-benchmarks`, trained loop checkpoints, prior runs to resume |
| `/kaggle/working/` | **Read-write** | **20 GB** | **Yes** (saved as Notebook Output) | `runs/<run-name>/summary.json` + `.jsonl` checkpoints |
| `/tmp/` | **Read-write** | ~50+ GB | No (ephemeral) | `HF_HOME=/tmp/hf_cache` (auto-set by orchestrator), repo clone `/tmp/friday-loop-train` |

> **Why clone the repo into `/tmp/friday-loop-train`?** Keeping code + HF weights in `/tmp` guarantees `/kaggle/working/` stays clean and only contains your small evaluation outputs (`runs/<run-name>/`, ~10–30 MB), well below Kaggle's 20 GB output limit.

---

## 2. One-Time Dataset Upload (Local → Private Kaggle Dataset)

Our full 15-benchmark suite is **~5.7 GB** once the duplicate `screenspotv2_image.zip` is skipped. Upload it **once** as a private Kaggle Dataset so every future eval session mounts it instantly at `/kaggle/input/friday-lfm3-benchmarks/`:

```bash
# 1. Install Kaggle CLI locally (if not already installed)
.venv/bin/pip install kaggle
# Place your token from https://www.kaggle.com/settings -> API -> Create New Token
chmod 600 ~/.kaggle/kaggle.json

# 2. Stage benchmarks.tar + baseline_bf16_summary.json + dataset-metadata.json
cd friday-loop-train
.venv/bin/python scripts/pack_kaggle_benchmarks.py --kaggle-user <YOUR_KAGGLE_USERNAME>

# 3. Upload as a private Kaggle Dataset (Kaggle auto-extracts benchmarks.tar on mount)
kaggle datasets create -p /tmp/kaggle_friday_benchmarks
```

When you upload a trained Milestone 2/3 loop adapter checkpoint, use the exact same pattern (`kaggle datasets create -p <ckpt_dir>` or upload via the Kaggle UI) so it mounts at `/kaggle/input/<your-loop-ckpt>/`.

---

## 3. Running on Kaggle (`GPU T4 x2`)

Create a Kaggle Notebook with:
* **Accelerator:** `GPU T4 x2` (2 × 16 GB VRAM; `serve_lfm3_loop.py` auto-selects `torch.float16` for T4's `sm_75` Tensor Cores and runs 2 independent data-parallel replicas on ports `8090` and `8091`)
* **Internet:** `On` (for `git clone` and downloading `LiquidAI/LFM3-Omni-2B` into `/tmp/hf_cache`)
* **Input Datasets:** Attach `friday-lfm3-benchmarks` + your loop checkpoint dataset.

### Cell 1 — Clone Repo into `/tmp`
```python
!git clone <YOUR_REPO_URL> /tmp/friday-loop-train
%cd /tmp/friday-loop-train
```

### Cell 2 — Fast `T=1 / T=2 / T=3` Stratified Gate (`--limit 200`, ~15–25 min each)
Outputs automatically save to `/kaggle/working/runs/<run-name>/` and print a `delta` column against `baseline_bf16`:
```python
for T in (1, 2, 3):
    !python evals/run_kaggle_dual_t4.py \
        --model-path LiquidAI/LFM3-Omni-2B \
        --loop-adapter /kaggle/input/<your-loop-ckpt> \
        --loop-steps {T} \
        --bench-dir /kaggle/input/friday-lfm3-benchmarks/benchmarks \
        --compare-to /kaggle/input/friday-lfm3-benchmarks/baseline_bf16_summary.json \
        --run-name loop_m3_T{T}_gate200 \
        --limit 200
```

### Cell 3 — Full 100% Matrix (`13,258` samples, ~1.5–2.5 hrs on `2 × T4`)
```python
!python evals/run_kaggle_dual_t4.py \
    --model-path LiquidAI/LFM3-Omni-2B \
    --loop-adapter /kaggle/input/<your-loop-ckpt> \
    --loop-steps 3 \
    --bench-dir /kaggle/input/friday-lfm3-benchmarks/benchmarks \
    --compare-to /kaggle/input/friday-lfm3-benchmarks/baseline_bf16_summary.json \
    --run-name loop_m3_T3_full \
    --limit 0
```

---

## 4. Resuming After a Timeout & Pulling Results Back Locally

* **Resuming a partial Kaggle run:** Attach your previous notebook's Output as an Input dataset (mounted read-only at `/kaggle/input/<prev-notebook>/runs/<run-name>`) and pass `--resume-from /kaggle/input/<prev-notebook>/runs/<run-name>`. The orchestrator copies all existing `.jsonl` checkpoints into writable `/kaggle/working/runs/<run-name>/` and resumes from the exact next sample.
* **Saving & downloading results locally:**
  1. Run via **Save Version → Save & Run All** so `/kaggle/working/runs/` is persisted in the notebook's Output tab.
  2. Download locally with one command:
     ```bash
     kaggle kernels output <YOUR_KAGGLE_USERNAME>/<NOTEBOOK_SLUG> -p friday-loop-train/runs/
     ```
