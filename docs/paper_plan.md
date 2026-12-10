# Research Paper Plan

**Working Title:**  
*Zero-Forgetting Depth Refinement: Retrofitting Frozen Multimodal Models with Recurrent Bridges and Per-Loop LoRA*

**Target Compute:** Kabré Supercomputer (CeNAT, Costa Rica — L40S GPUs)  
**Target Artifact:** Technical paper (arXiv / workshop / conference submission) + reproducible configs, evaluation harness, and lightweight loop-adapter weights.

---

## 1. Core Motivation

Standard supervised fine-tuning (SFT) trades general capabilities for narrow task gains via **catastrophic forgetting**. For omni-modal foundation models such as `LFM3-Omni-2B`—which unify **audio, video, image, and text** inside a single shared 24-layer tri-hybrid backbone—degrading any modality during post-training is unacceptable.

We study a **zero-forgetting alternative**:
1. **Bit-Exact Base Preservation (`T = 1`):** Keep 100% of base backbone, vision, and audio weights frozen. Single-pass inference (`T = 1`) remains bit-for-bit identical to stock `LFM3-Omni-2B`, guaranteeing zero regression across audio, video, image, and text.
2. **Test-Time Refinement ("Wiggle Room") at `T ≥ 2`:** Attach lightweight recurrent-depth bridges (~4 MB BF16) over a symmetric middle block (`L7–L14`, two full tri-hybrid cycles) and optional **per-loop LoRA** adapters that activate strictly on refinement passes (`loop_step ≥ 1`).
3. **Constant Memory Footprint:** Trade modest test-time compute (`T = 1 → 2 → 3`) for deeper reasoning and 4-bit quantization resilience without multiplying base RAM/VRAM.

---

## 2. Primary Research Questions

1. **RQ1 (0-LoRA Pure Recurrence):** How much reasoning and held-out NLL gain (`ΔNLL(T=1 → T)`) can a ~4 MB bridge alone unlock on a 100% frozen hybrid multimodal backbone?
2. **RQ2 (Per-Loop LoRA vs. Capacity):** Does activating separate low-rank adapters per refinement pass (`loop_step ≥ 1`) unlock monotonic scaling through `T = 3` (and zero-shot `T = 4`) where 0-LoRA plateaus?
3. **RQ3 (Recurrence vs. Standard LoRA):** At matched trainable parameter count, does recurrent depth + per-loop LoRA outperform standard `T = 1` LoRA while preserving zero forgetting across audio, video, image, and text?
4. **RQ4 (Bridge Architecture, Optimizers & Quantization):** How do `glm_damp`, `gated`, `loopres`, and `open` bridges (plus `AdamW` vs. `Muon` / `Grokfast`) compare on stability, gate health, and `BF16` vs. `Q4_K_M` quantization rescue?

---

## 3. Controlled Experimental Matrix (Kabré L40S Sweep)

All runs share identical data shards (`data/processed`, seed `42`, Rust-decontaminated) and identical frozen `LFM3-Omni-2B` base weights:

| Group | Condition | Purpose |
|---|---|---|
| **Baseline** | Stock `LFM3-Omni-2B` (`T=1`) | Zero-forgetting reference across text, image, audio, video |
| **Control 1** | Parameter-matched `T=1` Standard LoRA | Separates *recurrent compute* gains from raw SFT parameter count |
| **0-LoRA Bridges** | `glm_damp`, `gated`, `loopres`, `open` (`AdamW` / `Muon`) | Tests pure-recurrence bridge designs (~4 MB) |
| **Per-Loop LoRA** | `loop_lora_glm_damp`, `loop_lora_gated` (`loop_step ≥ 1`) | Tests pass-specific refinement capacity with bit-exact `T=1` |
| **Control 2** | Shared-Loop LoRA (`loop_step ≥ 1`, shared weights across passes) | Isolates *per-pass specialization* vs. shared-pass LoRA |
| **Decoding & Quant** | `T ∈ {1, 2, 3, 4}` × `{BF16, Q4_K_M}` × `{± LoopCD}` | Same-weights depth scaling, extrapolation, quantization rescue |

---

## 4. Evaluation & Telemetry Suite

- **Same-Weights Depth Scaling:** Held-out `NLL(T=1, 2, 3, 4)` and `ΔNLL(T=1 → T)` on identical checkpoints.
- **Zero-Forgetting Multimodal Audit:** Verify `T=1` parity (bit-exact) and evaluate `T=1, 2, 3` across text reasoning, tool-calling (BFCL / OpenFriday), vision/GUI, audio, and video tasks.
- **Mechanistic Telemetry:** Pass-to-pass relative hidden deltas (`pass_rel_delta`), gate activation distributions (`gate_mean`, `gate_std`, `gate_open_frac`), depth-attention entropy (for `LoopRes`), and latency-vs-accuracy Pareto curves.

---

## 5. Paper Outline

1. **Abstract & Introduction:** Catastrophic forgetting in omni-modal models; zero-forgetting test-time depth refinement.
2. **Method:** Tri-hybrid `LFM3` virtual cache isolation (`ShortConv` + GQA KV), recurrent bridges (`glm_damp`, `gated`, `loopres`), and pass-gated Per-Loop LoRA (`loop_step ≥ 1`).
3. **Experimental Setup:** Data pipeline & contamination audit (`rust_dataprep`), Kabré L40S training protocol, controlled baselines.
4. **Main Results:** Depth-scaling curves (`T=1 → 2 → 3 → 4`), downstream accuracy, multimodal preservation, and `Q4_K_M` quantization rescue.
5. **Ablations & Mechanistic Analysis:** 0-LoRA vs. Shared-Loop LoRA vs. Per-Loop LoRA; bridge & optimizer ablations; gate/delta dynamics.
6. **Limitations & Conclusion:** Latency trade-offs, adaptive early-exit / speculative drafting (Milestone 5), and open-source release.
