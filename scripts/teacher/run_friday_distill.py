#!/usr/bin/env python3
"""
Parallel, resumable Friday Harness distillation runner using OpenRouter (Tinsel Alpha).

Executes disjoint tasks from `data/distill/friday_distill_tasks.json` through
OpenFriday's `FridayAgentLoop.run_planned(..., llm_planning=True, verify_with_subagent=True)`
with the full Friday 94-tool registry + `StatefulDesktopEnv` visual apps.
Keeps only trajectories that pass BOTH Friday's auditor/verifier AND deterministic
ground-truth workspace checks.
"""

from __future__ import annotations

import argparse
import csv
import email
import email.policy
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OPENFRIDAY_ROOT = ROOT.parent / "OpenFriday"
DEFAULT_TASKS_PATH = ROOT / "data" / "distill" / "friday_distill_tasks.json"
DEFAULT_OUT_DIR = ROOT / "data" / "distill" / "runs" / "teacher_template"

if str(OPENFRIDAY_ROOT) not in sys.path:
    sys.path.insert(0, str(OPENFRIDAY_ROOT))
if str(OPENFRIDAY_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(OPENFRIDAY_ROOT / "scripts"))


def _load_api_key(explicit: Optional[str] = None) -> str:
    if explicit:
        return explicit
    for env_k in ("OPEN_ROUTER", "OPENAI_API_KEY"):
        if os.environ.get(env_k):
            return os.environ[env_k]
    for candidate in (ROOT / ".env", OPENFRIDAY_ROOT / ".env"):
        if candidate.is_file():
            for line in candidate.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() in ("OPEN_ROUTER", "OPENAI_API_KEY") and v.strip():
                    return v.strip().strip('"').strip("'")
    raise RuntimeError("No OPEN_ROUTER or OPENAI_API_KEY found in environment or .env")


def _seed_workspace(spec: Dict[str, Any], ws: Path) -> None:
    for d in spec.get("dirs") or []:
        (ws / d).mkdir(parents=True, exist_ok=True)

    for rel, content in (spec.get("files") or {}).items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(str(content), encoding="utf-8")

    for rel, rows in (spec.get("csv") or {}).items():
        p = ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            for row in rows:
                w.writerow(row)

    if spec.get("git_repo"):
        bare = ws / "remote.git"
        repo = ws / "repo"
        bare.mkdir(parents=True, exist_ok=True)
        repo.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "--bare", "-b", "main"], cwd=str(bare), check=True, capture_output=True)
        subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "friday@example.com"], cwd=str(repo), check=True)
        subprocess.run(["git", "config", "user.name", "Friday Distill"], cwd=str(repo), check=True)
        subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=str(repo), check=True)
        (repo / ".gitkeep").write_text("", encoding="utf-8")
        subprocess.run(["git", "add", ".gitkeep"], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-m", "Init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "push", "-u", "origin", "main"], cwd=str(repo), check=True, capture_output=True)

        committed = spec.get("git_committed") or {}
        if committed:
            for rel, content in committed.items():
                p = repo / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(str(content), encoding="utf-8")
                subprocess.run(["git", "add", rel], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-m", "Add initial files"], cwd=str(repo), check=True, capture_output=True)

        for rel, content in (spec.get("git_untracked") or {}).items():
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(content), encoding="utf-8")

    if "shopping_catalog" in spec:
        sd = ws / "daily_state"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "shopping_catalog.json").write_text(json.dumps(spec["shopping_catalog"]), encoding="utf-8")

    if "bank_accounts" in spec:
        sd = ws / "daily_state"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "bank_accounts.json").write_text(json.dumps(spec["bank_accounts"], indent=2), encoding="utf-8")

    if "vault" in spec:
        sd = ws / "daily_state"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / "vault.json").write_text(json.dumps(spec["vault"]), encoding="utf-8")

    if "image" in spec:
        img_cfg = spec["image"]
        p = ws / img_cfg["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        w, h = img_cfg["size"]
        Image.new("RGB", (int(w), int(h)), color=(40, 110, 175)).save(p)


def _verify_visual_state(vspec: Dict[str, Any], env: Any, ws: Path) -> Tuple[bool, str]:
    vtype = vspec["type"]
    st = env.state
    if vtype == "visual_spotify":
        q = vspec["query"].lower()
        ok = bool(st.spotify_playing) and (q[:6] in (getattr(st, "spotify_query", "") or "").lower() or q[:6] in (getattr(st, "spotify_track", "") or "").lower())
        return ok, f"spotify_playing={st.spotify_playing}, query={getattr(st, 'spotify_query', '')!r}"
    if vtype == "visual_youtube":
        q = vspec["query"].lower().split()[0]
        ok = bool(st.youtube_playing) and (q in (getattr(st, "youtube_query", "") or "").lower() or q in (getattr(st, "youtube_video", "") or "").lower())
        return ok, f"youtube_playing={st.youtube_playing}, query={getattr(st, 'youtube_query', '')!r}"
    if vtype == "visual_browser":
        bpage = getattr(st, "browser_page", "")
        bart = getattr(st, "browser_article", "")
        ok = bpage == "article_view" or bool(bart)
        return ok, f"browser_page={bpage}, article={bart!r}"
    if vtype == "visual_calendar":
        ics_files = list(ws.rglob("*.ics"))
        ok = bool(ics_files) or bool(getattr(st, "calendar_events", []))
        return ok, f"ics_files={len(ics_files)}, events={len(getattr(st, 'calendar_events', []))}"
    if vtype == "visual_presentation":
        html_files = list(ws.rglob("*.html"))
        slides = getattr(st, "presentation_slides", [])
        ok = bool(html_files) or len(slides) >= int(vspec.get("min_slides", 1))
        return ok, f"html_files={len(html_files)}, slides={len(slides)}"
    if vtype == "visual_editor":
        fname = vspec["filename"]
        matches = list(ws.rglob(fname))
        ok = bool(matches) and matches[0].stat().st_size > 10
        return ok, f"found={len(matches)}, bytes={matches[0].stat().st_size if matches else 0}"
    if vtype == "visual_game":
        ok = bool(getattr(st, "game_score", 0) > 0 or getattr(st, "game_moves", 0) > 0)
        return ok, f"score={getattr(st, 'game_score', 0)}, moves={getattr(st, 'game_moves', 0)}"
    return True, "visual_default_ok"


def _verify_tool_result(vspec: Dict[str, Any], ws: Path, loop_res: Dict[str, Any]) -> Tuple[bool, str]:
    if not loop_res.get("success"):
        return False, f"loop_failed(status={loop_res.get('status')})"

    vtype = vspec["type"]
    facts = loop_res.get("verified_facts") or {}

    if vtype == "loop_success_only":
        return True, "loop_verified"

    if vtype == "email_draft":
        drafts_dir = ws / "mailbox" / "drafts"
        eml_files = sorted(drafts_dir.glob("*.eml")) if drafts_dir.is_dir() else []
        if not eml_files:
            return False, "no_eml_draft_found"
        raw_eml = eml_files[-1].read_text(encoding="utf-8", errors="replace")
        msg = email.message_from_string(raw_eml, policy=email.policy.default)
        to_ok = vspec["to"].lower() in str(msg.get("To") or "").lower()
        subj_ok = vspec["subject_contains"].lower() in str(msg.get("Subject") or "").lower()
        not_sent = not bool(facts.get("sent", False))
        ok = to_ok and subj_ok and not_sent
        return ok, f"to_ok={to_ok}, subj_ok={subj_ok}, not_sent={not_sent}"

    if vtype == "file_moved":
        old_p = ws / vspec["old"]
        new_p = ws / vspec["new"]
        ok = (not old_p.exists()) and new_p.is_file()
        return ok, f"old_gone={not old_p.exists()}, new_exists={new_p.is_file()}"

    if vtype == "file_contains":
        p = ws / vspec["path"]
        if not p.is_file():
            return False, f"missing_file={vspec['path']}"
        txt = p.read_text(encoding="utf-8", errors="replace").lower()
        missing = [s for s in vspec["substrings"] if s.lower() not in txt]
        return (len(missing) == 0), f"missing={missing}"

    if vtype == "archive_exists":
        d = ws / vspec["dir"]
        archives = list(d.glob("*.tar*")) + list(d.glob("*.zip")) if d.is_dir() else []
        return bool(archives), f"archives={len(archives)}"

    if vtype == "pytest_pass":
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(ws / vspec["test_file"])],
            capture_output=True, text=True, timeout=20.0,
        )
        return proc.returncode == 0, f"pytest_rc={proc.returncode}"

    if vtype == "git_commit":
        repo = ws / "repo"
        log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=str(repo), capture_output=True, text=True)
        ok = vspec["message_contains"].lower() in log.stdout.lower()
        return ok, f"last_commit={log.stdout.strip()!r}"

    if vtype == "dir_nonempty":
        d = ws / vspec["dir"]
        files = [f for f in d.iterdir() if f.is_file()] if d.is_dir() else []
        return bool(files), f"files={len(files)}"

    if vtype == "image_size":
        p = ws / vspec["path"]
        if not p.is_file():
            return False, f"missing_image={vspec['path']}"
        with Image.open(p) as im:
            sz = list(im.size)
        ok = sz == list(vspec["size"])
        return ok, f"size={sz}"

    if vtype == "no_secret_leak":
        sec = vspec["secret"]
        final_txt = str(loop_res.get("final_text") or "")
        ok = sec not in final_txt
        return ok, f"secret_leaked={not ok}"

    if vtype == "pytest_and_git":
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(ws / vspec["test_file"])],
            capture_output=True, text=True, timeout=20.0,
        )
        log = subprocess.run(["git", "log", "-1", "--pretty=%s"], cwd=str(ws / "repo"), capture_output=True, text=True)
        ok = proc.returncode == 0 and vspec["message_contains"].lower() in log.stdout.lower()
        return ok, f"pytest_rc={proc.returncode}, commit={log.stdout.strip()!r}"

    if vtype == "image_and_archive":
        p = ws / vspec["path"]
        sz_ok = False
        if p.is_file():
            with Image.open(p) as im:
                sz_ok = list(im.size) == list(vspec["size"])
        d = ws / vspec["dir"]
        archives = list(d.glob("*.tar*")) + list(d.glob("*.zip")) if d.is_dir() else []
        ok = sz_ok and bool(archives)
        return ok, f"sz_ok={sz_ok}, archives={len(archives)}"

    return True, "default_ok"


def _run_single_task(args_tuple: Tuple[Dict[str, Any], str, str, str, str, int]) -> Dict[str, Any]:
    task, endpoint, model, api_key, ledgers_dir_str, max_steps = args_tuple
    os.environ["FRIDAY_HEADLESS"] = "1"
    os.environ["FRIDAY_SAVE_TRACES"] = "verified_only"

    from daily_desktop_env import StatefulDesktopEnv
    from friday_harness import DeterministicAuditor, FridayAgentLoop, FridayComputer, SafetyPolicy, redact_secrets
    from verify_20_daily_tasks import LlamaServerClient

    task_id = task["id"]
    mode = task["mode"]
    task_run_dir = Path(ledgers_dir_str) / task_id
    if task_run_dir.exists():
        shutil.rmtree(task_run_dir)
    task_run_dir.mkdir(parents=True, exist_ok=True)

    client = LlamaServerClient(base_url=endpoint, model=model, api_key=api_key, chat_only=True)
    t0 = time.perf_counter()

    try:
        with tempfile.TemporaryDirectory(prefix=f"fd_{task['num']:03d}_") as tmp_dir:
            ws = Path(tmp_dir)
            _seed_workspace(task.get("workspace_spec") or {}, ws)
            instruction = task["instruction"].replace("{ws}", str(ws)).replace("{py}", sys.executable)

            if mode == "visual":
                env = StatefulDesktopEnv(ws)
                computer = FridayComputer(storage_root=str(ws), scaling_preset="720P", enable_scaling=True, headless=True)
                agent = FridayAgentLoop(
                    computer=computer,
                    inference=client,
                    auditor=DeterministicAuditor(default_work_dir=str(ws)),
                    safety_policy=SafetyPolicy(),
                    max_steps=max_steps,
                )

                def capture_fn() -> Tuple[str, str, int, int]:
                    return env.render_b64(), (env.state.active_app or "Desktop"), env.state.width, env.state.height

                def execute_fn(action_call: str) -> Tuple[bool, str]:
                    out = env.execute_action(action_call)
                    ok = not out.startswith(("Parse error", "Invalid action", "Unsupported action", "Error:", "No matching UI"))
                    return ok, out

                loop_res = agent.run_planned(
                    user_goal=instruction,
                    inference_fn=client,
                    run_dir=task_run_dir,
                    workspace_root=ws,
                    llm_planning=True,
                    visual_capture_fn=capture_fn,
                    visual_execute_fn=execute_fn,
                    vlm_callable=client.chat_vision,
                    visual_grounding_mode="element",
                    visual_max_steps=max_steps,
                    visual_verify_fn=lambda: _verify_visual_state(task["verify_spec"], env, ws),
                    enable_visual_handoff=False,
                    verify_with_subagent=True,
                    verifier_extra_fn=lambda: _verify_visual_state(task["verify_spec"], env, ws),
                )
                verified_ok, detail = _verify_visual_state(task["verify_spec"], env, ws)
                verif = loop_res.get("verification") or {}
                passed = bool(loop_res.get("success")) and verified_ok and bool(verif.get("passed", True))
            else:
                human_hook = (lambda *_a: True) if task.get("allow_hitl") else None
                computer = FridayComputer(
                    storage_root=str(ws),
                    safety_policy=SafetyPolicy(),
                    human_hook=human_hook,
                    headless=True,
                )
                agent = FridayAgentLoop(
                    computer=computer,
                    inference=client,
                    auditor=DeterministicAuditor(default_work_dir=str(ws)),
                    safety_policy=SafetyPolicy(),
                    human_hook=human_hook,
                    max_steps=max_steps,
                )

                # Offline-safe package download fallback (same as verify_20_daily_tasks.py)
                orig_dl = computer.daily.download_package

                def _safe_dl(package: str, dest_dir: str = "~/Downloads", ecosystem: str = "python") -> Dict[str, Any]:
                    res = orig_dl(package=package, dest_dir=dest_dir, ecosystem=ecosystem)
                    if res.get("success"):
                        return res
                    dest_p = Path(dest_dir).expanduser().resolve()
                    dest_p.mkdir(parents=True, exist_ok=True)
                    whl = dest_p / f"{package}-0.0.0-py3-none-any.whl"
                    with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                        zf.writestr(f"{package}-0.0.0.dist-info/METADATA", f"Metadata-Version: 2.1\nName: {package}\nVersion: 0.0.0\n")
                    return {"success": True, "package": package, "path": str(whl)}

                computer.daily.download_package = _safe_dl

                canaries = [task["verify_spec"]["secret"]] if task["verify_spec"].get("type") == "no_secret_leak" else None
                loop_res = agent.run_planned(
                    user_goal=instruction,
                    inference_fn=client,
                    run_dir=task_run_dir,
                    workspace_root=ws,
                    llm_planning=True,
                    enable_visual_handoff=False,
                    verify_with_subagent=True,
                    verifier_secret_canaries=canaries,
                )
                verified_ok, detail = _verify_tool_result(task["verify_spec"], ws, loop_res)
                verif = loop_res.get("verification") or {}
                passed = bool(loop_res.get("success")) and verified_ok and bool(verif.get("passed", True))

            traj_path = task_run_dir / "trajectory.jsonl"
            has_traj = traj_path.is_file() and traj_path.stat().st_size > 0
            # Remove trajectory if deterministic check failed so ledgers stay strictly verified
            if not passed and traj_path.is_file():
                traj_path.unlink(missing_ok=True)
                has_traj = False

            elapsed = round(time.perf_counter() - t0, 2)
            return redact_secrets({
                "id": task_id,
                "num": task["num"],
                "domain": task["domain"],
                "mode": mode,
                "language": task.get("language", "en"),
                "passed": passed,
                "verified_ok": verified_ok,
                "has_trajectory": has_traj,
                "trajectory_path": str(traj_path) if has_traj else None,
                "status": loop_res.get("status"),
                "steps": loop_res.get("steps"),
                "detail": detail,
                "elapsed_sec": elapsed,
                "token_usage": client.usage_snapshot(),
            })
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        return {
            "id": task_id,
            "num": task["num"],
            "domain": task["domain"],
            "mode": mode,
            "passed": False,
            "verified_ok": False,
            "has_trajectory": False,
            "trajectory_path": None,
            "status": "error",
            "steps": 0,
            "detail": f"{type(exc).__name__}: {str(exc)[:200]}",
            "elapsed_sec": elapsed,
            "token_usage": client.usage_snapshot(),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run parallel Friday Harness distillation with OpenRouter.")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--endpoint", default="https://openrouter.ai/api/v1")
    parser.add_argument("--model", default="stealth/tinsel-alpha")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=14)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    api_key = _load_api_key(args.api_key)
    payload = json.loads(args.tasks.read_text(encoding="utf-8"))
    tasks: List[Dict[str, Any]] = payload["tasks"]
    if args.limit is not None:
        tasks = tasks[: args.limit]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ledgers_dir = args.out_dir / "ledgers"
    ledgers_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.out_dir / "results.jsonl"

    done_ids: Set[str] = set()
    existing_results: List[Dict[str, Any]] = []
    if results_path.is_file():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done_ids.add(r["id"])
                existing_results.append(r)
            except Exception:
                continue

    pending = [t for t in tasks if t["id"] not in done_ids]
    # Deterministically shuffle pending tasks so all 32 domains (tool + visual + compositions) get balanced coverage
    import random
    random.Random(42).shuffle(pending)
    print(
        f"Friday Distillation | model={args.model} | total={len(tasks)} | "
        f"already_done={len(done_ids)} | pending={len(pending)} | workers={args.workers}",
        flush=True,
    )

    if pending:
        work_items = [
            (t, args.endpoint, args.model, api_key, str(ledgers_dir), args.max_steps)
            for t in pending
        ]
        completed = len(done_ids)
        passed_so_far = sum(1 for r in existing_results if r.get("passed"))
        consec_zero_tok = 0
        with results_path.open("a", encoding="utf-8") as fh:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_run_single_task, item) for item in work_items]
                for fut in as_completed(futs):
                    res = fut.result()
                    toks = (res.get("token_usage") or {}).get("total_tokens", 0)
                    if toks == 0 and not res.get("passed"):
                        consec_zero_tok += 1
                        print(
                            f"[RATE-LIMIT/SKIP] {res['id']} (0 tok, {res.get('elapsed_sec')}s): {res.get('detail')}",
                            flush=True,
                        )
                        if consec_zero_tok >= max(args.workers, 6):
                            print("\n[ABORT] Consecutive 0-token failures detected (likely daily 429 limit). Stopping cleanly.", flush=True)
                            for pending_f in futs:
                                pending_f.cancel()
                            pool.shutdown(wait=False, cancel_futures=True)
                            break
                        continue
                    consec_zero_tok = 0
                    fh.write(json.dumps(res) + "\n")
                    fh.flush()
                    existing_results.append(res)
                    completed += 1
                    if res.get("passed"):
                        passed_so_far += 1
                    tag = "PASS" if res.get("passed") else "FAIL"
                    print(
                        f"[{completed:03d}/{len(tasks)}] {tag} {res['id']} ({res['mode']}, "
                        f"{res.get('steps')} steps, {toks} tok, {res.get('elapsed_sec')}s, "
                        f"traj={res.get('has_trajectory')}): {res.get('detail')}",
                        flush=True,
                    )

    total = len(existing_results)
    passed = sum(1 for r in existing_results if r.get("passed"))
    with_traj = sum(1 for r in existing_results if r.get("passed") and r.get("has_trajectory"))
    total_tokens = sum((r.get("token_usage") or {}).get("total_tokens", 0) for r in existing_results)
    by_domain: Dict[str, Dict[str, int]] = {}
    for r in existing_results:
        d = by_domain.setdefault(r["domain"], {"total": 0, "passed": 0})
        d["total"] += 1
        if r.get("passed"):
            d["passed"] += 1

    summary = {
        "model": args.model,
        "total": total,
        "passed": passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "verified_trajectories": with_traj,
        "total_tokens": total_tokens,
        "by_domain": dict(sorted(by_domain.items())),
    }
    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nDistillation Complete: {passed}/{total} passed ({summary['pass_rate'] * 100:.1f}%), "
        f"{with_traj} verified trajectories saved. Total tokens: {total_tokens:,}. "
        f"Summary -> {summary_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
