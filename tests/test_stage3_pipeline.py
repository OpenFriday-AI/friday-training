"""End-to-end tests for Phase 3B Stage-3 dataset generation, decontamination, and RQ2/RQ3 evals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.rq2_knowledge_delegation import (  # noqa: E402
    DEFAULT_BENCHMARK as RQ2_BENCHMARK,
    _oracle_delegation_policy,
    evaluate_rq2,
)
from evals.rq3_desktop_generalization import (  # noqa: E402
    DEFAULT_SUITES as RQ3_SUITES,
    _deterministic_profile_runner,
    evaluate_rq3_suite,
)
from scripts.data.audit_friday_tokens import audit  # noqa: E402
from scripts.data.build_stage3_shards import build_stage3_shards  # noqa: E402
from scripts.data.generate_stage3_trajectories import (  # noqa: E402
    generate_dry_run_trajectories,
)
from scripts.data.v3_harness_contract import (  # noqa: E402
    FRIDAY_V3_SYSTEM_PROMPT,
    verify_frozen_core24_alignment,
)


def test_frozen_v3_core24_and_knowledge_tools_alignment() -> None:
    info = verify_frozen_core24_alignment()
    assert info["core_count"] == 24
    assert info["knowledge_count"] == 4
    assert info["total_loaded"] >= 28


def test_stage3_generation_decontamination_and_token_audit(tmp_path: Path) -> None:
    records = generate_dry_run_trajectories(count_per_pillar=3, seed=42)
    assert len(records) == 12
    assert {r["pillar"] for r in records} == {1, 2, 3, 4}

    # Inject a deliberately contaminated sample copied verbatim from sealed RQ2 eval
    rq2_data = json.loads(RQ2_BENCHMARK.read_text(encoding="utf-8"))
    sealed_prompt = rq2_data["items"][0]["prompt"]
    contaminated_rec = {
        "id": "deliberate_leak_test",
        "source": "leak_test",
        "category": "knowledge_delegation_search",
        "pillar": 1,
        "tools": [],
        "messages": [
            {"role": "system", "content": FRIDAY_V3_SYSTEM_PROMPT},
            {"role": "user", "content": sealed_prompt},
            {"role": "assistant", "thinking": "", "content": "Leaked answer."},
        ],
    }

    # Also inject an exact duplicate to verify rust_dataprep SHA-256 dedup
    all_records = records + [records[0], contaminated_rec]
    in_jsonl = tmp_path / "stage3_raw.jsonl"
    in_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "processed_stage3"
    report = build_stage3_shards(input_jsonls=[in_jsonl], output_dir=out_dir)

    assert report["max_context_tokens"] == 32_768
    assert report["raw_count"] == 14
    assert report["after_exact_dedup"] == 13
    assert report["eval_reference_texts"] > 0
    assert report["contaminated_dropped"] == 1
    assert report["clean_total"] == 12
    assert report["train_count"] + report["val_count"] == 12

    # Run official LFM3 structural & token-ID audit on generated Parquet shards
    audit(out_dir)


def test_suite_b_control_and_treatment_configs() -> None:
    b1 = yaml.safe_load((ROOT / "configs" / "suite_b1_knowledge_heavy.yaml").read_text(encoding="utf-8"))
    b2 = yaml.safe_load((ROOT / "configs" / "suite_b2_delegation_first.yaml").read_text(encoding="utf-8"))

    assert b1["seed"] == b2["seed"] == 42
    assert b1["max_context_tokens"] == b2["max_context_tokens"] == 32_768
    assert abs(sum(b1["mixture_weights"].values()) - 1.0) < 1e-6
    assert abs(sum(b2["mixture_weights"].values()) - 1.0) < 1e-6
    assert b2["mixture_weights"]["stage3_pillar1_search_delegation"] > b1["mixture_weights"]["stage3_pillar1_search_delegation"]
    assert b2["mixture_weights"]["stage3_pillar2_honest_abstention"] > b1["mixture_weights"]["stage3_pillar2_honest_abstention"]
    assert b2["mixture_weights"]["assistant_replay_general_qa"] < b1["mixture_weights"]["assistant_replay_general_qa"]


def test_sealed_rq2_and_rq3_eval_harnesses() -> None:
    rq2_report = evaluate_rq2(RQ2_BENCHMARK, policy_fn=_oracle_delegation_policy)
    m = rq2_report["metrics"]
    assert m["open_book_accuracy"] == 1.0
    assert m["closed_book_hallucination_rate"] == 0.0
    assert m["tool_delegation_precision"] == 1.0
    assert m["tool_delegation_recall"] == 1.0
    assert m["abstention_calibration"] == 1.0
    assert m["helpfulness_score"] == 1.0

    for suite in RQ3_SUITES:
        core_res = evaluate_rq3_suite(suite, profile="core", runner_fn=_deterministic_profile_runner)
        legacy_res = evaluate_rq3_suite(suite, profile="legacy", runner_fn=_deterministic_profile_runner)
        assert core_res["task_success_rate"] == 1.0
        assert core_res["schema_compliance_rate"] == 1.0
        assert core_res["available_tool_count"] < legacy_res["available_tool_count"]
