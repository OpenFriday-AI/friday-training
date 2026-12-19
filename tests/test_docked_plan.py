import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from scripts.data.audit_friday_tokens import check_row
from scripts.data.build_stage3_shards import ROOT, _render_record
from scripts.data.docked_plan import PLAN_CATEGORY
from scripts.data.prepare_dataset import resolve_openfriday_dir


def test_mirrored_contract():
    runtime = resolve_openfriday_dir(ROOT)
    if runtime is None:
        pytest.skip("No sibling OpenFriday checkout")
    local = ROOT / "scripts/data/docked_plan.py"
    assert local.read_bytes() == (Path(runtime) / "friday_harness/runtime/docked_plan.py").read_bytes()


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(str(ROOT / "models/LFM3-Omni-2B"), local_files_only=True, trust_remote_code=False)


@pytest.mark.parametrize("goals", [[], ["Open Calendar"], ["Open Calendar", "Show next Tuesday"]])
def test_planner_shard(tokenizer, goals):
    record = {"category": PLAN_CATEGORY, "request": "Show next Tuesday in Calendar", "goals": goals}
    row = _render_record(record, tokenizer)
    assert check_row(row) == (1, 0)
    assert json.loads(row["messages_json"])[-1]["content"] == json.dumps(goals)
    with pytest.raises(ValueError):
        check_row(dict(row, rendered_text=row["rendered_text"].replace("<think></think>", "<think>x</think>")))
    with pytest.raises(ValueError):
        _render_record(dict(record, tools=["bash"]), tokenizer)


def test_over_budget_target(tokenizer):
    with pytest.raises(ValueError, match="budget"):
        _render_record({"category": PLAN_CATEGORY, "request": "Example", "goals": [str(i) + "x " * 45 + "z"
                                                                                for i in range(4)]}, tokenizer)


def test_planner_collection_and_audit(tmp_path):
    from scripts.data.audit_friday_tokens import audit
    from scripts.data.build_stage3_shards import build_stage3_shards

    cases = [
        ("Find a café in Maps", ["Open Maps", "Find a café in Maps"]),
        ("Send that to him", []),
        ("Open Calendar", ["Open Calendar"]),
        ("Open calculator!", ["Open Calculator"]),
    ]
    path = tmp_path / "collection.jsonl"
    path.write_text("".join(json.dumps(dict(category=PLAN_CATEGORY, request=q, goals=g)) + "\n" for q, g in cases))
    out = tmp_path / "out"
    report = build_stage3_shards(input_jsonls=[path], output_dir=out)
    assert report["clean_total"] == 3
    audit(out)
    with path.open("a") as stream:
        stream.write(json.dumps(dict(category=PLAN_CATEGORY, request="Open Calendar", goals=[])) + "\n")
    with pytest.raises(ValueError, match="Conflicting"):
        build_stage3_shards(input_jsonls=[path], output_dir=out)
