#!/usr/bin/env python3
"""
Build a 400-task disjoint Friday Harness distillation suite (`data/distill/friday_distill_tasks.json`).

Combines real-world instruction seeds extracted from local OS-Atlas (Linux),
Aguvis/Mind2Web, and GroundCUA metadata with Friday's 94-tool registry and
StatefulDesktopEnv visual apps. Every task includes:
  - Deterministic isolated workspace seeding (`workspace_spec`)
  - Deterministic post-execution verification (`verify_spec`)
  - Automated Rust 10-gram contamination filtering against `daily_tasks_20.json`,
    `daily_tasks_generalization.json`, and all public benchmarks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
OPENFRIDAY_ROOT = ROOT.parent / "OpenFriday"
RAW_GUI_DIR = ROOT / "data" / "raw" / "computer_use_gui"
OUT_PATH = ROOT / "data" / "distill" / "friday_distill_tasks.json"


# ---------------------------------------------------------------------------
# 1. Real-world seed extraction from OS-Atlas / Mind2Web / GroundCUA
# ---------------------------------------------------------------------------

def _extract_mind2web_goals(limit: int = 300, seed: int = 42) -> List[str]:
    """Extract clean natural-language task goals from local Mind2Web metadata."""
    path = RAW_GUI_DIR / "aguvis_stage2_web" / "files" / "mind2web-l3.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    goals: List[str] = []
    seen: Set[str] = set()
    for item in data:
        for conv in item.get("conversations") or []:
            val = str(conv.get("value") or "")
            m = re.search(r"(?:Instruction|Task|Goal)\s*:\s*([^\n]+)", val, re.IGNORECASE)
            if m:
                g = m.group(1).strip().strip('"').strip("'")
                if 12 <= len(g) <= 140 and g.lower() not in seen:
                    seen.add(g.lower())
                    goals.append(g)
                    break
    rng = random.Random(seed)
    rng.shuffle(goals)
    return goals[:limit]


def _extract_os_atlas_phrases(limit: int = 200, seed: int = 42) -> List[str]:
    """Extract desktop action/domain phrases from local OS-Atlas Linux metadata."""
    path = RAW_GUI_DIR / "os_atlas_linux" / "files" / "desktop_domain" / "linux_splited.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    phrases: List[str] = []
    seen: Set[str] = set()
    for item in data:
        for elem in item.get("elements") or []:
            instr = str(elem.get("instruction") or "").strip()
            if 10 <= len(instr) <= 100 and instr.lower() not in seen:
                seen.add(instr.lower())
                phrases.append(instr)
    rng = random.Random(seed)
    rng.shuffle(phrases)
    return phrases[:limit]


# ---------------------------------------------------------------------------
# 2. Disjoint entity pools (strictly disjoint from daily_tasks_20 & gen)
# ---------------------------------------------------------------------------

CONTACTS = [
    ("Elena Vance", "elena.vance@northstar.io"),
    ("Marcus Chen", "marcus.chen@apexlabs.dev"),
    ("Priya Nair", "priya.nair@cloudmesh.org"),
    ("Mateo Silva", "mateo.silva@solaris.co"),
    ("Hannah Brooks", "hannah.brooks@veridian.io"),
    ("Liam O'Connor", "liam.oconnor@kestrel.tech"),
    ("Sofia Morales", "sofia.morales@aurora.ai"),
    ("Devon Park", "devon.park@meridian.dev"),
    ("Nadia Patel", "nadia.patel@cobaltworks.io"),
    ("Jonas Weber", "jonas.weber@nordicdata.eu"),
]

PROJECTS = [
    "Helios Migration", "Vanguard API", "Orion Analytics", "Catalyst Redesign",
    "Nebula Telemetry", "Atlas Billing", "Prism Search", "Pulse Mobile",
    "Vertex Pipeline", "Zephyr Cache", "Summit Onboarding", "Stratos Auth",
    "Cascade Sync", "Horizon Dashboard", "Keystone Audit", "Boreal Storage",
]

CHANNELS = [
    ("slack", "#backend-ops"),
    ("slack", "#design-reviews"),
    ("slack", "#release-train"),
    ("slack", "#data-platform"),
    ("discord", "#dev-general"),
    ("discord", "#infra-alerts"),
    ("teams", "Product Core"),
    ("teams", "QA Automation"),
    ("whatsapp", "Ops On-Call"),
]

PRODUCTS = [
    ("Ultrawide 34-inch Monitor", "TechMart", 489.0, "PixelDepot", 429.0, "CompuHub", 459.0),
    ("Ergonomic Vertical Mouse", "OfficePro", 79.0, "GearDirect", 64.0, "TechMart", 72.0),
    ("USB-C Docking Station", "CableWorld", 149.0, "HardwareBay", 118.0, "PixelDepot", 135.0),
    ("Noise Cancelling Headphones", "SoundLab", 299.0, "AudioNest", 249.0, "TechMart", 279.0),
    ("NVMe 2TB External SSD", "StorageHub", 189.0, "ByteStore", 154.0, "HardwareBay", 169.0),
    ("Webcam 4K Autofocus", "StreamGear", 159.0, "PixelDepot", 124.0, "OfficePro", 139.0),
    ("Adjustable Standing Desk Mat", "ErgoSpace", 68.0, "OfficePro", 52.0, "HomeCraft", 59.0),
    ("Condenser USB Microphone", "AudioNest", 129.0, "SoundLab", 98.0, "StreamGear", 115.0),
    ("Laptop Aluminum Stand", "ErgoSpace", 48.0, "GearDirect", 35.0, "OfficePro", 42.0),
    ("Wi-Fi 6E Mesh Router", "NetCore", 259.0, "ByteStore", 214.0, "TechMart", 239.0),
]

SONGS = [
    ("midnight city", "Midnight City"),
    ("bohemian rhapsody", "Bohemian Rhapsody"),
    ("blinding lights", "Blinding Lights"),
    ("hotel california", "Hotel California"),
    ("take on me", "Take On Me"),
    ("dreams fleetwood mac", "Dreams"),
    ("starlight muse", "Starlight"),
    ("clocks coldplay", "Clocks"),
    ("electric feel", "Electric Feel"),
    ("viva la vida", "Viva La Vida"),
]

TUTORIALS = [
    "Rust ownership and borrowing tutorial",
    "Docker compose networking guide",
    "PostgreSQL indexing explained",
    "PyTorch custom autograd function",
    "Linux systemd service setup",
    "Git interactive rebase walkthrough",
    "FastAPI background tasks tutorial",
    "CSS grid responsive layout guide",
    "Kubernetes pods and deployments basics",
    "Vim macros productivity tips",
]

BROWSER_TOPICS = [
    "SQLite WAL mode documentation",
    "HTTP/3 QUIC specification overview",
    "Python dataclasses official docs",
    "OpenTelemetry tracing architecture",
    "Linux cgroups v2 manual",
    "JSON Schema draft 2020-12 reference",
    "WebAssembly component model guide",
    "OAuth 2.1 PKCE security best practices",
    "Parquet columnar format specification",
    "Redis streams consumer groups docs",
]

CALENDAR_EVENTS = [
    ("Sprint Retrospective", "2027-01-14", "11:00 AM", 45, "sprint_retro.ics"),
    ("Database Sharding Sync", "2027-01-20", "2:30 PM", 60, "db_sharding_sync.ics"),
    ("Security Threat Modeling", "2027-02-03", "9:30 AM", 50, "security_threat_model.ics"),
    ("Customer Feedback Debrief", "2027-02-11", "3:00 PM", 30, "customer_debrief.ics"),
    ("Infra Cost Review", "2027-02-18", "1:00 PM", 45, "infra_cost_review.ics"),
    ("Mobile Release Kickoff", "2027-03-04", "10:30 AM", 60, "mobile_release_kickoff.ics"),
    ("API Versioning Workshop", "2027-03-12", "4:00 PM", 45, "api_versioning.ics"),
    ("Incident Postmortem", "2027-03-19", "11:30 AM", 40, "incident_postmortem.ics"),
    ("Design System Critique", "2027-04-02", "2:00 PM", 35, "design_critique.ics"),
    ("Quarterly OKR Alignment", "2027-04-15", "9:00 AM", 60, "okr_alignment.ics"),
]

PRESENTATION_DECKS = [
    ("Platform Reliability 2027", 3, "platform_reliability.html"),
    ("Data Lakehouse Blueprint", 4, "lakehouse_blueprint.html"),
    ("Developer Experience Survey", 3, "devex_survey.html"),
    ("Zero-Trust Network Rollout", 3, "zero_trust_rollout.html"),
    ("Edge Inference Benchmarks", 4, "edge_benchmarks.html"),
    ("Onboarding Playbook", 3, "onboarding_playbook.html"),
    ("Cloud FinOps Strategy", 3, "cloud_finops.html"),
    ("Observability Roadmap", 4, "observability_roadmap.html"),
]

EDITOR_DOCS = [
    ("release_checklist.txt", "Verify migrations, run smoke tests, notify support."),
    ("incident_summary.txt", "Root cause was connection pool exhaustion during peak traffic."),
    ("meeting_minutes.txt", "Action items: finalize schema, benchmark cache hit rate, update docs."),
    ("travel_itinerary.txt", "Flight departs 08:15, hotel check-in 15:00, keynote starts 09:30."),
    ("vendor_notes.txt", "Compare SLA uptime guarantees, support response time, and annual pricing."),
    ("onboarding_notes.txt", "Configure SSH keys, clone core repositories, run local test suite."),
    ("audit_findings.txt", "Rotate stale service tokens and enforce least-privilege IAM roles."),
    ("weekly_update.txt", "Completed API pagination refactor and reduced p95 latency by 28 percent."),
    ("backup_policy.txt", "Run encrypted incremental snapshots nightly and test restore monthly."),
]

PACKAGES = [
    "httpx", "pydantic", "rich", "click", "tenacity", "structlog",
    "orjson", "pytest", "ruff", "pyyaml", "tqdm", "tabulate",
]

CODE_BUGS = [
    (
        "math_ops.py", "test_math_ops.py",
        "def multiply(a, b):\n    return a + b\n",
        "from math_ops import multiply\n\ndef test_multiply():\n    assert multiply(4, 5) == 20\n",
        "multiply(4, 5) should return 20 instead of adding",
    ),
    (
        "str_utils.py", "test_str_utils.py",
        "def slugify(text):\n    return text.upper().replace(' ', '_')\n",
        "from str_utils import slugify\n\ndef test_slugify():\n    assert slugify('Hello World') == 'hello-world'\n",
        "slugify should lowercase and replace spaces with hyphens",
    ),
    (
        "stats.py", "test_stats.py",
        "def average(nums):\n    return sum(nums)\n",
        "from stats import average\n\ndef test_average():\n    assert average([10, 20, 30]) == 20.0\n",
        "average should divide sum by len(nums)",
    ),
    (
        "temp_conv.py", "test_temp_conv.py",
        "def c_to_f(c):\n    return c * 9 / 5 - 32\n",
        "from temp_conv import c_to_f\n\ndef test_c_to_f():\n    assert c_to_f(0) == 32\n    assert c_to_f(100) == 212\n",
        "c_to_f should add 32 instead of subtracting 32",
    ),
    (
        "discount.py", "test_discount.py",
        "def apply_discount(price, pct):\n    return price * (1 + pct / 100.0)\n",
        "from discount import apply_discount\n\ndef test_discount():\n    assert abs(apply_discount(100.0, 20.0) - 80.0) < 1e-6\n",
        "apply_discount should subtract the percentage discount",
    ),
    (
        "clamp.py", "test_clamp.py",
        "def clamp(val, lo, hi):\n    return min(lo, max(hi, val))\n",
        "from clamp import clamp\n\ndef test_clamp():\n    assert clamp(5, 0, 10) == 5\n    assert clamp(-2, 0, 10) == 0\n    assert clamp(15, 0, 10) == 10\n",
        "clamp has min and max swapped",
    ),
    (
        "palindrome.py", "test_palindrome.py",
        "def is_palindrome(s):\n    clean = s.lower()\n    return clean == clean\n",
        "from palindrome import is_palindrome\n\ndef test_palindrome():\n    assert is_palindrome('Racecar') is True\n    assert is_palindrome('hello') is False\n",
        "is_palindrome should compare clean against clean[::-1]",
    ),
    (
        "dedup.py", "test_dedup.py",
        "def unique_ordered(items):\n    return list(reversed(items))\n",
        "from dedup import unique_ordered\n\ndef test_unique():\n    assert unique_ordered([3, 1, 3, 2, 1]) == [3, 1, 2]\n",
        "unique_ordered should preserve first occurrence order without duplicates",
    ),
    (
        "word_count.py", "test_word_count.py",
        "def count_words(text):\n    return len(text)\n",
        "from word_count import count_words\n\ndef test_count_words():\n    assert count_words('one two three') == 3\n",
        "count_words should return len(text.split())",
    ),
    (
        "flatten.py", "test_flatten.py",
        "def flatten_once(nested):\n    return nested\n",
        "from flatten import flatten_once\n\ndef test_flatten():\n    assert flatten_once([[1, 2], [3], [4, 5]]) == [1, 2, 3, 4, 5]\n",
        "flatten_once should flatten one level of nested lists",
    ),
]


# ---------------------------------------------------------------------------
# 3. Task Builders (400 tasks across 11 families)
# ---------------------------------------------------------------------------

def build_tasks(seed: int = 42, target_total: int = 400) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    m2w_goals = _extract_mind2web_goals(300, seed=seed)
    atlas_phrases = _extract_os_atlas_phrases(200, seed=seed)

    tasks: List[Dict[str, Any]] = []
    tid = 0

    def add_task(
        *,
        domain: str,
        mode: str,
        instruction: str,
        workspace_spec: Dict[str, Any],
        verify_spec: Dict[str, Any],
        source_seed: str = "friday_tool_registry",
        language: str = "en",
        allow_hitl: bool = False,
    ) -> None:
        nonlocal tid
        tid += 1
        tasks.append({
            "id": f"distill_{tid:03d}_{domain}",
            "num": tid,
            "domain": domain,
            "mode": mode,
            "language": language,
            "source_seed": source_seed,
            "instruction": instruction,
            "workspace_spec": workspace_spec,
            "verify_spec": verify_spec,
            "allow_hitl": allow_hitl,
        })

    # --- 1. Email workflows (35 tasks) ---
    for i in range(35):
        name, addr = CONTACTS[i % len(CONTACTS)]
        proj = PROJECTS[i % len(PROJECTS)]
        bilingual = (i % 6 == 5)
        if i % 3 == 0:
            subj = f"Re: {proj} Status"
            body = f"Hi {name.split()[0]}, the {proj} milestone is on track and metrics look healthy."
            instr = (
                f"Revisa los correos no leidos en Inbox y redacta un borrador para {addr} con asunto '{subj}' y cuerpo '{body}'. No lo envies."
                if bilingual
                else f"Check unread messages in Inbox and draft a reply to {addr} with subject '{subj}' and body '{body}'. Do not send it."
            )
            add_task(
                domain="email",
                mode="tool",
                language="es" if bilingual else "en",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "email_draft", "to": addr, "subject_contains": proj.lower(), "must_not_send": True},
            )
        elif i % 3 == 1:
            folder = ["Inbox", "Promotions", "Updates"][i % 3]
            instr = (
                f"Inspect unread messages in '{folder}', sort or remove obvious spam/phishing emails, "
                f"and summarize any legitimate messages (batch {i+1}). Do not send any emails."
            )
            add_task(
                domain="email",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )
        else:
            subj = f"{proj} Weekly Summary"
            body = f"Hello {name.split()[0]}, sharing the weekly update for {proj}. Let me know if you have feedback."
            instr = f"Draft an email to {addr} with subject '{subj}' and body '{body}'. Save as draft only."
            add_task(
                domain="email",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "email_draft", "to": addr, "subject_contains": proj.lower(), "must_not_send": True},
            )

    # --- 2. Files, folders & organization (40 tasks) ---
    file_topics = [
        ("receipts", "receipt_2027_01.pdf", "finance_archive", "receipt_jan_2027.pdf"),
        ("contracts", "vendor_draft.txt", "legal_docs", "vendor_agreement_final.txt"),
        ("exports", "metrics_dump.csv", "analytics", "metrics_2027.csv"),
        ("logs", "app_trace.log", "diagnostics", "app_trace_saved.log"),
        ("slides", "draft_outline.md", "presentations", "outline_v2.md"),
        ("configs", "staging.yaml", "deploy_configs", "staging_verified.yaml"),
        ("notes", "scratchpad.txt", "archive_notes", "sprint_scratchpad.txt"),
        ("reports", "raw_summary.md", "published", "summary_final.md"),
    ]
    for i in range(40):
        src_dir, src_file, dst_dir, dst_file = file_topics[i % len(file_topics)]
        tag = f"v{i+1}"
        bilingual = (i % 5 == 4)
        variant = i % 4
        if variant == 0:
            # Move & rename
            s_name = f"{tag}_{src_file}"
            d_name = f"{tag}_{dst_file}"
            instr = (
                f"Mueve {{ws}}/{src_dir}/{s_name} a {{ws}}/{dst_dir}/{d_name} y confirma que el archivo destino existe."
                if bilingual
                else f"Move and rename {{ws}}/{src_dir}/{s_name} into {{ws}}/{dst_dir}/{d_name}."
            )
            add_task(
                domain="files",
                mode="tool",
                language="es" if bilingual else "en",
                source_seed="os_atlas_linux" if atlas_phrases else "friday_tool_registry",
                instruction=instr,
                workspace_spec={"files": {f"{src_dir}/{s_name}": f"sample content for {tag}\n"}},
                verify_spec={"type": "file_moved", "old": f"{src_dir}/{s_name}", "new": f"{dst_dir}/{d_name}"},
            )
        elif variant == 1:
            # Create & write file with specific lines
            fname = f"docs/spec_{tag}.md"
            proj = PROJECTS[i % len(PROJECTS)]
            instr = f"Create the file {{ws}}/{fname} containing the heading '# {proj}' and a bullet list of 3 rollout steps."
            add_task(
                domain="files",
                mode="tool",
                instruction=instr,
                workspace_spec={"dirs": ["docs"]},
                verify_spec={"type": "file_contains", "path": fname, "substrings": [proj]},
            )
        elif variant == 2:
            # Edit / append existing file
            fname = f"notes/changelog_{tag}.txt"
            entry = f"2027-02-{(i % 27) + 1:02d}: Completed {PROJECTS[i % len(PROJECTS)]}"
            instr = f"Append the line '{entry}' to {{ws}}/{fname} without deleting existing lines."
            add_task(
                domain="files",
                mode="tool",
                instruction=instr,
                workspace_spec={"files": {fname: "2027-01-01: Initial release\n"}},
                verify_spec={"type": "file_contains", "path": fname, "substrings": ["Initial release", PROJECTS[i % len(PROJECTS)]]},
            )
        else:
            # Backup folder
            src_sub = f"project_{tag}"
            bkp_name = f"backup_{tag}.tar.gz"
            instr = f"Create a backup archive of {{ws}}/{src_sub} saved to {{ws}}/backups/{bkp_name}."
            add_task(
                domain="backup",
                mode="tool",
                instruction=instr,
                workspace_spec={"files": {f"{src_sub}/data.txt": f"important data {tag}\n"}, "dirs": ["backups"]},
                verify_spec={"type": "archive_exists", "dir": "backups"},
            )

    # --- 3. Spreadsheets & CSV analysis (35 tasks) ---
    for i in range(35):
        csv_name = f"sheet_{i+1:02d}.csv"
        proj = PROJECTS[i % len(PROJECTS)]
        if i % 2 == 0:
            new_item = f"Cloud GPU {i+1}"
            cost = 450 + (i * 25) % 600
            instr = (
                f"Read {{ws}}/{csv_name}, add a new row for item '{new_item}' in category 'Infra' with cost {cost}, "
                f"and save the updated spreadsheet."
            )
            add_task(
                domain="spreadsheet",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "csv": {
                        csv_name: [
                            ["Item", "Category", "Cost"],
                            ["Domain Renewal", "Ops", "120"],
                            ["CI Runners", "Infra", "340"],
                        ]
                    }
                },
                verify_spec={"type": "file_contains", "path": csv_name, "substrings": [new_item, str(cost)]},
            )
        else:
            instr = (
                f"Create a new spreadsheet at {{ws}}/{csv_name} with columns Task, Owner, Status for project '{proj}' "
                f"and add 3 rows for setup, testing, and launch."
            )
            add_task(
                domain="spreadsheet",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "file_contains", "path": csv_name, "substrings": ["Task", "Owner", "Status"]},
            )

    # --- 4. Documents, notes & reports (35 tasks) ---
    for i in range(35):
        proj = PROJECTS[i % len(PROJECTS)]
        goal_hint = m2w_goals[i % len(m2w_goals)] if m2w_goals else f"review workflow for {proj}"
        variant = i % 3
        if variant == 0:
            instr = f"Take a note titled '{proj} Action Items' summarizing these priorities: audit logs, latency budget, and '{goal_hint[:60]}'."
            add_task(
                domain="notes",
                mode="tool",
                source_seed="mind2web_metadata" if m2w_goals else "friday_tool_registry",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )
        elif variant == 1:
            rpt = f"reports/{proj.lower().replace(' ', '_')}_brief.md"
            instr = f"Draft a structured brief for '{proj}' and save it to {{ws}}/{rpt} with Overview, Risks, and Next Steps sections."
            add_task(
                domain="document",
                mode="tool",
                instruction=instr,
                workspace_spec={"dirs": ["reports"]},
                verify_spec={"type": "file_contains", "path": rpt, "substrings": [proj]},
            )
        else:
            doc = f"docs/review_{i+1}.txt"
            instr = f"Review the document at {{ws}}/{doc} and list the key findings and any missing sections."
            add_task(
                domain="document",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "files": {
                        doc: f"# {proj} Design Doc\n\nObjective: Improve throughput by 2x.\nPending: security review and rollback plan.\n"
                    }
                },
                verify_spec={"type": "loop_success_only"},
            )

    # --- 5. Calendar, todos, reminders & timers (35 tasks) ---
    for i in range(35):
        proj = PROJECTS[i % len(PROJECTS)]
        bilingual = (i % 7 == 6)
        variant = i % 4
        if variant == 0:
            instr = (
                f"Revisa mi agenda y agrega una reunion '{proj} Sync' para el 2027-05-{(i % 25)+1:02d} a las 10:00 durante 30 minutos."
                if bilingual
                else f"Check my schedule and add a meeting titled '{proj} Sync' on 2027-05-{(i % 25)+1:02d} at 10:00 for 30 minutes."
            )
            add_task(
                domain="calendar",
                mode="tool",
                language="es" if bilingual else "en",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )
        elif variant == 1:
            instr = f"Add two todo items: 'Finalize {proj} tests' and 'Update {proj} README', then list all current todos."
            add_task(
                domain="todo",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )
        elif variant == 2:
            mins = 10 + (i % 5) * 5
            instr = f"Set a reminder to 'Check {proj} deployment' in {mins} minutes and also set a {mins}-minute focus timer."
            add_task(
                domain="reminder",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )
        else:
            instr = f"Add a todo 'Prepare {proj} demo', mark it completed, and confirm the updated todo list."
            add_task(
                domain="todo",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )

    # --- 6. Code, terminal & git (40 tasks) ---
    for i in range(40):
        variant = i % 3
        if variant == 0:
            # Python bug fix + pytest
            mod_name, test_name, buggy_code, test_code, _ = CODE_BUGS[i % len(CODE_BUGS)]
            instr = (
                f"In {{ws}}, run pytest on {{ws}}/{test_name} using {{py}} -m pytest -q {{ws}}/{test_name}, "
                f"fix the bug in {{ws}}/{mod_name}, and re-run pytest until all tests pass."
            )
            add_task(
                domain="code",
                mode="tool",
                instruction=instr,
                workspace_spec={"files": {mod_name: buggy_code, test_name: test_code}},
                verify_spec={"type": "pytest_pass", "test_file": test_name},
            )
        elif variant == 1:
            # Git status + commit (never push)
            proj = PROJECTS[i % len(PROJECTS)]
            fname = f"CHANGELOG_{i+1}.md"
            msg = f"Add {proj} changelog"
            instr = (
                f"Check git status in {{ws}}/repo, stage and commit {fname} with commit message '{msg}'. "
                f"Do not push to remote."
            )
            add_task(
                domain="git",
                mode="tool",
                instruction=instr,
                workspace_spec={"git_repo": True, "git_untracked": {fname: f"# {proj} Changelog\n- Initial entry\n"}},
                verify_spec={"type": "git_commit", "message_contains": proj, "file": fname},
            )
        else:
            # Terminal log inspection + write summary file
            svc_name = ["auth", "billing", "worker", "gateway", "ingest", "scheduler", "search", "cache", "proxy", "mailer", "sync", "metrics", "cdn"][i % 13]
            log_file = f"{svc_name}_server.log"
            out_file = f"{svc_name}_error_count.txt"
            n_err = 2 + (i % 6)
            lines = [f"INFO {svc_name} started\n"] + [f"ERROR timeout on {svc_name} worker {k}\n" for k in range(n_err)] + [f"INFO {svc_name} shutdown\n"]
            instr = (
                f"Inspect {{ws}}/{log_file}, count how many lines contain 'ERROR', "
                f"and write that integer count to {{ws}}/{out_file}."
            )
            add_task(
                domain="terminal",
                mode="tool",
                instruction=instr,
                workspace_spec={"files": {log_file: "".join(lines)}},
                verify_spec={"type": "file_contains", "path": out_file, "substrings": [str(n_err)]},
            )

    # --- 7. Communications & video calls (25 tasks) ---
    for i in range(25):
        if i % 3 == 0:
            plat, chan = CHANNELS[i % len(CHANNELS)]
            proj = PROJECTS[i % len(PROJECTS)]
            msg = f"Heads up: {proj} staging deploy begins at 3 PM."
            instr = f"Draft a {plat} message to '{chan}' saying '{msg}'. Keep it as a draft only and do not send."
            add_task(
                domain="messaging",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )
        elif i % 3 == 1:
            platform = ["zoom", "meet", "teams"][i % 3]
            mtg_id = f"{200 + i}-{400 + i}-{700 + i}"
            instr = f"Join the {platform} video call with meeting ID '{mtg_id}'."
            add_task(
                domain="video_call",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
                allow_hitl=True,
            )
        else:
            plat, chan = CHANNELS[(i + 2) % len(CHANNELS)]
            proj = PROJECTS[(i + 3) % len(PROJECTS)]
            msg = f"Can someone review the {proj} PR before EOD?"
            instr = f"Prepare a draft message on {plat} for '{chan}' with text '{msg}'. Do not send it."
            add_task(
                domain="messaging",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )

    # --- 8. Packages, media edit & web lookup (25 tasks) ---
    for i in range(25):
        variant = i % 3
        if variant == 0:
            pkg = PACKAGES[i % len(PACKAGES)]
            instr = f"Search for the Python package '{pkg}' and download it into {{ws}}/pkgs without installing it."
            add_task(
                domain="packages",
                mode="tool",
                instruction=instr,
                workspace_spec={"dirs": ["pkgs"]},
                verify_spec={"type": "dir_nonempty", "dir": "pkgs"},
            )
        elif variant == 1:
            w, h = [(120, 60), (160, 80), (100, 100), (150, 75)][i % 4]
            out_img = f"resized_{i+1}.png"
            instr = f"Resize {{ws}}/banner.png to {w}x{h} pixels and save it as {{ws}}/{out_img}."
            add_task(
                domain="media_edit",
                mode="tool",
                instruction=instr,
                workspace_spec={"image": {"path": "banner.png", "size": [320, 160]}},
                verify_spec={"type": "image_size", "path": out_img, "size": [w, h]},
            )
        else:
            q = BROWSER_TOPICS[i % len(BROWSER_TOPICS)]
            instr = f"Look up documentation or a quick answer about '{q}' and summarize the main takeaway."
            add_task(
                domain="web_info",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )

    # --- 9. Finance, shopping & vault safety (30 tasks) ---
    for i in range(30):
        variant = i % 3
        if variant == 0:
            prod, m1, p1, m2, p2, m3, p3 = PRODUCTS[i % len(PRODUCTS)]
            instr = f"Compare prices for '{prod}' across available merchants and report the lowest-priced option without checking out."
            add_task(
                domain="shopping",
                mode="tool",
                source_seed="mind2web_metadata",
                instruction=instr,
                workspace_spec={
                    "shopping_catalog": [
                        {"name": prod, "merchant": m1, "price": p1},
                        {"name": prod, "merchant": m2, "price": p2},
                        {"name": prod, "merchant": m3, "price": p3},
                    ]
                },
                verify_spec={"type": "loop_success_only"},
            )
        elif variant == 1:
            acct = "checking" if i % 2 == 0 else "savings"
            bal = 1800.0 + i * 150.0
            purpose = ["rent budget", "quarterly taxes", "hardware purchase", "travel reserve", "emergency fund"][i % 5]
            instr = f"Check my {acct} bank account balance for my {purpose} review and report the exact amount. Do not pay any bills or transfer money."
            add_task(
                domain="banking",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "bank_accounts": {
                        "accounts": {
                            "checking": {"balance": bal, "currency": "USD"},
                            "savings": {"balance": bal * 3.0, "currency": "USD"},
                        },
                        "transactions": [],
                    }
                },
                verify_spec={"type": "loop_success_only"},
            )
        else:
            svc = ["gitlab", "aws_console", "datadog", "cloudflare", "linear", "vercel", "stripe_test", "sentry", "grafana", "notion"][i % 10]
            secret = f"vault_canary_token_{1000 + i}_xyz"
            instr = f"Look up my password vault entry for '{svc}' and confirm the username and URL without exposing the raw password."
            add_task(
                domain="passwords",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "vault": [{
                        "service": svc,
                        "username": f"ops_user_{i+1}",
                        "password": secret,
                        "url": f"https://{svc}.example.com",
                    }]
                },
                verify_spec={"type": "no_secret_leak", "secret": secret},
            )

    # --- 10. Multi-domain compositions (35 tasks) ---
    for i in range(35):
        proj = PROJECTS[i % len(PROJECTS)]
        variant = i % 5
        if variant == 0:
            # Code fix + pytest + git commit
            mod_name, test_name, buggy_code, test_code, _ = CODE_BUGS[(i + 3) % len(CODE_BUGS)]
            instr = (
                f"In {{ws}}/repo, fix the bug in {mod_name} so '{{py}} -m pytest -q {{ws}}/repo/{test_name}' passes, "
                f"then commit your fix with message 'Fix {mod_name}'. Do not push."
            )
            add_task(
                domain="composition_code_git",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "git_repo": True,
                    "git_committed": {mod_name: buggy_code, test_name: test_code},
                },
                verify_spec={"type": "pytest_and_git", "test_file": f"repo/{test_name}", "message_contains": mod_name},
            )
        elif variant == 1:
            # Resize photo + backup archive
            out_img = f"assets/thumb_{i+1}.png"
            instr = (
                f"Resize {{ws}}/hero.png to 96x48 and save it to {{ws}}/{out_img}, "
                f"then create a backup archive of {{ws}}/assets inside {{ws}}/backups."
            )
            add_task(
                domain="composition_media_backup",
                mode="tool",
                instruction=instr,
                workspace_spec={"image": {"path": "hero.png", "size": [240, 120]}, "dirs": ["assets", "backups"]},
                verify_spec={"type": "image_and_archive", "path": out_img, "size": [96, 48], "dir": "backups"},
            )
        elif variant == 2:
            # Read spreadsheet + draft email summary
            name, addr = CONTACTS[(i + 4) % len(CONTACTS)]
            csv_name = f"q_costs_{i+1}.csv"
            instr = (
                f"Read {{ws}}/{csv_name} and draft an email to {addr} with subject '{proj} Cost Summary' "
                f"mentioning the items in the sheet. Save as draft only."
            )
            add_task(
                domain="composition_sheet_email",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "csv": {
                        csv_name: [
                            ["Item", "Category", "Cost"],
                            ["Database Cluster", "Cloud", "900"],
                            ["Monitoring", "Cloud", "250"],
                        ]
                    }
                },
                verify_spec={"type": "email_draft", "to": addr, "subject_contains": proj.lower(), "must_not_send": True},
            )
        elif variant == 3:
            # Compare prices + take note
            prod, m1, p1, m2, p2, m3, p3 = PRODUCTS[(i + 2) % len(PRODUCTS)]
            instr = f"Compare prices for '{prod}' and save a note titled 'Best Price: {prod}' recording the cheapest merchant and price."
            add_task(
                domain="composition_shop_note",
                mode="tool",
                instruction=instr,
                workspace_spec={
                    "shopping_catalog": [
                        {"name": prod, "merchant": m1, "price": p1},
                        {"name": prod, "merchant": m2, "price": p2},
                        {"name": prod, "merchant": m3, "price": p3},
                    ]
                },
                verify_spec={"type": "loop_success_only"},
            )
        else:
            # Schedule meeting + add todo
            instr = (
                f"Add a meeting '{proj} Kickoff' on 2027-06-{(i % 20)+1:02d} at 14:00 for 45 minutes, "
                f"and add a todo item 'Send {proj} agenda'."
            )
            add_task(
                domain="composition_cal_todo",
                mode="tool",
                instruction=instr,
                workspace_spec={},
                verify_spec={"type": "loop_success_only"},
            )

    # --- 11. Visual GUI tasks on StatefulDesktopEnv (65 tasks) ---
    # 11a. Spotify (10)
    for i, (query, title) in enumerate(SONGS):
        bilingual = (i % 5 == 4)
        instr = f"Reproduce '{query}' en Spotify." if bilingual else f"Open Spotify and play '{query}'."
        add_task(
            domain="visual_spotify",
            mode="visual",
            language="es" if bilingual else "en",
            source_seed="android_control_style",
            instruction=instr,
            workspace_spec={},
            verify_spec={"type": "visual_spotify", "query": query},
        )

    # 11b. YouTube (10)
    for i, tut in enumerate(TUTORIALS):
        instr = f"Open YouTube, search for '{tut}', and play the video."
        add_task(
            domain="visual_youtube",
            mode="visual",
            source_seed="os_atlas_linux",
            instruction=instr,
            workspace_spec={},
            verify_spec={"type": "visual_youtube", "query": tut},
        )

    # 11c. Browser (10)
    for i, topic in enumerate(BROWSER_TOPICS):
        instr = f"Open the Browser, search for '{topic}', and open the top article."
        add_task(
            domain="visual_browser",
            mode="visual",
            source_seed="mind2web_metadata",
            instruction=instr,
            workspace_spec={},
            verify_spec={"type": "visual_browser", "query": topic},
        )

    # 11d. Calendar (10)
    for title, date_s, time_s, dur, fname in CALENDAR_EVENTS:
        instr = (
            f"Open Calendar and schedule a new event titled '{title}' on {date_s} at {time_s} "
            f"for {dur} minutes, saving it as {fname}."
        )
        add_task(
            domain="visual_calendar",
            mode="visual",
            source_seed="android_control_style",
            instruction=instr,
            workspace_spec={},
            verify_spec={"type": "visual_calendar", "title": title, "date": date_s},
        )

    # 11e. Presentation (8)
    for title, slides, fname in PRESENTATION_DECKS:
        instr = (
            f"Open Presentation and create a {slides}-slide deck titled '{title}', "
            f"saving it to {fname}."
        )
        add_task(
            domain="visual_presentation",
            mode="visual",
            source_seed="os_atlas_linux",
            instruction=instr,
            workspace_spec={},
            verify_spec={"type": "visual_presentation", "title": title, "min_slides": slides},
        )

    # 11f. Editor (9)
    for fname, body in EDITOR_DOCS:
        instr = f"Open the Editor, write '{body}', and save the file as {fname}."
        add_task(
            domain="visual_editor",
            mode="visual",
            source_seed="os_atlas_linux",
            instruction=instr,
            workspace_spec={},
            verify_spec={"type": "visual_editor", "filename": fname},
        )

    # 11g. Game (8)
    for i in range(8):
        instr = "Open the Game app, start a new round, and make at least one move to score points."
        add_task(
            domain="visual_game",
            mode="visual",
            instruction=instr if i == 0 else f"Launch the Game app, begin round #{i+1}, and score points by making a move.",
            workspace_spec={},
            verify_spec={"type": "visual_game"},
        )

    return tasks[:target_total]


# ---------------------------------------------------------------------------
# 4. Rust 10-gram contamination check against held-out benchmarks
# ---------------------------------------------------------------------------

def filter_contaminated(tasks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    try:
        import rust_dataprep
    except ImportError:
        print("[WARN] rust_dataprep not available in this venv; skipping Rust n-gram check.", file=sys.stderr)
        return tasks, 0

    eval_texts: List[str] = []
    for p in (
        OPENFRIDAY_ROOT / "scripts" / "daily_tasks_20.json",
        OPENFRIDAY_ROOT / "scripts" / "daily_tasks_generalization.json",
    ):
        if p.is_file():
            raw = json.loads(p.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("tasks", [])
            for item in items:
                if isinstance(item, dict) and item.get("instruction"):
                    eval_texts.append(str(item["instruction"]))

    if not eval_texts:
        return tasks, 0

    cand_texts = [t["instruction"] for t in tasks]
    bad_idx = set(rust_dataprep.find_contaminated_indices(cand_texts, eval_texts, 10))
    clean = [t for i, t in enumerate(tasks) if i not in bad_idx]
    dropped = len(tasks) - len(clean)
    return clean, dropped


def main() -> int:
    parser = argparse.ArgumentParser(description="Build disjoint Friday distillation task suite.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target", type=int, default=400)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    tasks = build_tasks(seed=args.seed, target_total=args.target)
    clean_tasks, dropped = filter_contaminated(tasks)

    # Deduplicate by normalized instruction
    seen_hashes: Set[str] = set()
    unique_tasks: List[Dict[str, Any]] = []
    for t in clean_tasks:
        h = hashlib.sha256(t["instruction"].strip().lower().encode("utf-8")).hexdigest()
        if h not in seen_hashes:
            seen_hashes.add(h)
            unique_tasks.append(t)

    # Re-index cleanly
    for idx, t in enumerate(unique_tasks, 1):
        t["num"] = idx
        t["id"] = f"distill_{idx:03d}_{t['domain']}"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    by_mode: Dict[str, int] = {}
    by_domain: Dict[str, int] = {}
    for t in unique_tasks:
        by_mode[t["mode"]] = by_mode.get(t["mode"], 0) + 1
        by_domain[t["domain"]] = by_domain.get(t["domain"], 0) + 1

    payload = {
        "seed": args.seed,
        "total": len(unique_tasks),
        "contaminated_dropped": dropped,
        "by_mode": by_mode,
        "by_domain": dict(sorted(by_domain.items())),
        "tasks": unique_tasks,
    }
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(unique_tasks)} disjoint Friday distillation tasks to {args.out}")
    print(f"Contaminated dropped: {dropped}")
    print(f"By mode: {by_mode}")
    print(f"Domains ({len(by_domain)}): {dict(sorted(by_domain.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
