"""End-to-end tests for Stage-3 dataset generation, decontamination, and sealed eval harnesses."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.knowledge_delegation_eval import (  # noqa: E402
    DEFAULT_BENCHMARK as DELEGATION_BENCHMARK,
    _oracle_delegation_policy,
    evaluate_knowledge_delegation,
)
from evals.desktop_generalization_eval import (  # noqa: E402
    DEFAULT_SUITES as DESKTOP_SUITES,
    _deterministic_profile_runner,
    evaluate_desktop_generalization,
)
from scripts.data.audit_friday_tokens import audit  # noqa: E402
from scripts.data.build_stage3_shards import build_stage3_shards  # noqa: E402
from scripts.data.generate_stage3_trajectories import (  # noqa: E402
    generate_dry_run_trajectories,
)
from scripts.data.v4_friday_mode_contract import (  # noqa: E402
    load_openfriday_symbols,
    verify_v4_contract_alignment,
)

FRIDAY_V3_SYSTEM_PROMPT = load_openfriday_symbols()["DOCKED_MODE_SYSTEM_PROMPT"]


def test_frozen_v3_core24_and_knowledge_tools_alignment() -> None:
    info = verify_v4_contract_alignment()
    assert info["docked_core_count"] == 24
    assert info["docked_total_with_knowledge"] >= 28


def test_stage3_generation_decontamination_and_token_audit(tmp_path: Path) -> None:
    records = generate_dry_run_trajectories(count_per_pillar=3, seed=42)
    assert len(records) == 12
    assert {r["pillar"] for r in records} == {1, 2, 3, 4}

    # Inject a deliberately contaminated sample copied verbatim from sealed delegation eval
    deleg_data = json.loads(DELEGATION_BENCHMARK.read_text(encoding="utf-8"))
    sealed_prompt = deleg_data["items"][0]["prompt"]
    contaminated_rec = {
        "id": "deliberate_leak_test",
        "source": "leak_test",
        "category": "knowledge_delegation_search",
        "pillar": 1,
        "tools": [],
        "messages": [
            {"role": "system", "content": "You are Friday, a helpful local assistant."},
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


def test_archived_ablation_configs_point_to_archive_pre_v1() -> None:
    b1 = yaml.safe_load((ROOT / "configs" / "archive" / "knowledge_heavy.yaml").read_text(encoding="utf-8"))
    b2 = yaml.safe_load((ROOT / "configs" / "archive" / "delegation_first.yaml").read_text(encoding="utf-8"))

    assert b1["seed"] == b2["seed"] == 42
    assert b1["max_context_tokens"] == b2["max_context_tokens"] == 32_768
    assert b1["sources"]["dataset_dir"] == b2["sources"]["dataset_dir"] == "data/archive_pre_v1"
    assert abs(sum(b1["track_weights"].values()) - 1.0) < 1e-6
    assert abs(sum(b2["track_weights"].values()) - 1.0) < 1e-6
    assert b2["track_weights"]["knowledge_delegation"] > b1["track_weights"]["knowledge_delegation"]
    assert b2["track_weights"]["openfriday_docked"] > b1["track_weights"]["openfriday_docked"]
    assert b2["track_weights"]["openfriday_friday_mode"] > b1["track_weights"]["openfriday_friday_mode"]
    assert b2["track_weights"]["general"] < b1["track_weights"]["general"]


def test_sealed_delegation_and_desktop_eval_harnesses() -> None:
    deleg_report = evaluate_knowledge_delegation(DELEGATION_BENCHMARK, policy_fn=_oracle_delegation_policy)
    m = deleg_report["metrics"]
    assert m["open_book_accuracy"] == 1.0
    assert m["closed_book_hallucination_rate"] == 0.0
    assert m["tool_delegation_precision"] == 1.0
    assert m["tool_delegation_recall"] == 1.0
    assert m["abstention_calibration"] == 1.0
    assert m["helpfulness_score"] == 1.0

    for suite in DESKTOP_SUITES:
        core_res = evaluate_desktop_generalization(suite, profile="core", runner_fn=_deterministic_profile_runner)
        legacy_res = evaluate_desktop_generalization(suite, profile="legacy", runner_fn=_deterministic_profile_runner)
        assert core_res["task_success_rate"] == 1.0
        assert core_res["schema_compliance_rate"] == 1.0
        assert core_res["available_tool_count"] < legacy_res["available_tool_count"]
