#!/usr/bin/env python3
"""Deterministic AST, comment-ban, artifact-hygiene, and FEATURE_MAP linter for friday-loop-train."""

from __future__ import annotations

import ast
import json
import re
import sys
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

ROOT = Path(__file__).resolve().parents[1]

SCAN_DIRS: tuple[str, ...] = ("src", "scripts", "evals")

FORBIDDEN_COMMENT_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "COMMENT_WORKAROUND",
        re.compile(r"#\s*(?:HACK|XXX|WORKAROUND|FIXME\s+hack|TODO\s+retry|sleep\s+because)\b", re.IGNORECASE),
        "Remove workaround comment; fix the root cause or encode the invariant in a lint rule or test.",
    ),
    (
        "BARE_NOQA",
        re.compile(r"#\s*noqa\s*(?:$|\s+#)", re.IGNORECASE),
        "Specify an explicit rule code (e.g. `# noqa: E402`) instead of bare `# noqa`.",
    ),
    (
        "BARE_TYPE_IGNORE",
        re.compile(r"#\s*type:\s*ignore\s*$", re.IGNORECASE),
        "Specify an explicit error code (e.g. `# type: ignore[arg-type]`) or fix the type.",
    ),
)

STRICT_NO_INLINE_COMMENT_FILES: frozenset[str] = frozenset(
    {
        "scripts/data/v5_contract.py",
        "scripts/data/generate_v5_skydive.py",
        "scripts/data/build_v5_skydive_scaffold.py",
        "scripts/data/docked_plan.py",
        "evals/check_skydive_gate.py",
        "scripts/verify.py",
    }
)

ALLOWED_STRICT_COMMENT_RE = re.compile(
    r"^#(?:!|\s*(?:noqa:\s*[A-Z0-9,\s]+|type:\s*ignore\[[^\]]+\]|(?:INVARIANT|PROTOCOL|DSP|SAFETY):))",
)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str
    fix: str


def _iter_python_files(root: Path, dirs: Sequence[str]) -> Iterable[Path]:
    for rel in dirs:
        base = root / rel
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            if any(part in {"__pycache__", ".venv", "target"} for part in path.parts):
                continue
            yield path


def _rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def _check_file(root: Path, path: Path) -> List[Violation]:
    rel = _rel(root, path)
    if rel == "scripts/lint_guardrails.py":
        return []
    violations: List[Violation] = []
    try:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
    except (OSError, SyntaxError) as exc:
        return [
            Violation(
                rule="SYNTAX_ERROR",
                path=rel,
                line=getattr(exc, "lineno", 1) or 1,
                message=f"Syntax error: {exc}",
                fix="Fix syntax error before running guardrails.",
            )
        ]

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            violations.append(
                Violation(
                    rule="BARE_EXCEPT",
                    path=rel,
                    line=node.lineno,
                    message="Bare `except:` swallows KeyboardInterrupt and SystemExit.",
                    fix="Catch a specific exception type instead of bare `except:`.",
                )
            )
        if isinstance(node, ast.AsyncFunctionDef):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "sleep"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == "time"
                ):
                    violations.append(
                        Violation(
                            rule="ASYNC_BLOCKING_SLEEP",
                            path=rel,
                            line=sub.lineno,
                            message="Blocking `time.sleep()` called inside `async def`.",
                            fix="Replace `time.sleep(...)` with `await asyncio.sleep(...)`.",
                        )
                    )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else ""
            if mod and "v3_harness_contract" in mod:
                violations.append(
                    Violation(
                        rule="LEGACY_V3_CONTRACT",
                        path=rel,
                        line=node.lineno,
                        message="Legacy v3_harness_contract was retired in Phase 0.",
                        fix="Import from `scripts.data.v5_contract` (or `v4_friday_mode_contract` for v1 archives).",
                    )
                )
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value == "/dev/null":
            violations.append(
                Violation(
                    rule="PORTABLE_DEVNULL",
                    path=rel,
                    line=node.lineno,
                    message="Hardcoded '/dev/null' path literal.",
                    fix="Use `os.devnull` or `subprocess.DEVNULL`.",
                )
            )

    try:
        with path.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                if tok.type != tokenize.COMMENT:
                    continue
                for rule, pat, fix in FORBIDDEN_COMMENT_PATTERNS:
                    if pat.search(tok.string):
                        violations.append(
                            Violation(
                                rule=rule,
                                path=rel,
                                line=tok.start[0],
                                message=f"Disallowed comment: {tok.string.strip()}",
                                fix=fix,
                            )
                        )
                if rel in STRICT_NO_INLINE_COMMENT_FILES and not ALLOWED_STRICT_COMMENT_RE.match(tok.string.strip()):
                    violations.append(
                        Violation(
                            rule="STRICT_INLINE_COMMENT_BAN",
                            path=rel,
                            line=tok.start[0],
                            message=f"Disallowed inline comment in strict module: {tok.string.strip()}",
                            fix="Delete explanatory comments (99% comment ban); use clear names, docstrings, or tagged `# INVARIANT:` / `# PROTOCOL:` / `# DSP:` notes only.",
                        )
                    )
    except (tokenize.TokenError, OSError, SyntaxError):
        pass

    return violations


def _expand_brace_path(spec: str) -> List[str]:
    match = re.search(r"\{([^{}]+)\}", spec)
    if not match:
        return [spec]
    prefix = spec[: match.start()]
    suffix = spec[match.end() :]
    out: List[str] = []
    for item in match.group(1).split(","):
        out.extend(_expand_brace_path(f"{prefix}{item.strip()}{suffix}"))
    return out


def _check_feature_map(root: Path) -> List[Violation]:
    fmap = root / "docs" / "FEATURE_MAP.md"
    if not fmap.exists():
        return [
            Violation(
                rule="FEATURE_MAP_MISSING",
                path="docs/FEATURE_MAP.md",
                line=1,
                message="docs/FEATURE_MAP.md is missing.",
                fix="Create docs/FEATURE_MAP.md indexing all modules.",
            )
        ]
    text = fmap.read_text(encoding="utf-8")
    violations: List[Violation] = []
    for label, directory in (
        ("src/lfm3_loop", root / "src" / "lfm3_loop"),
        ("evals", root / "evals"),
        ("scripts/data", root / "scripts" / "data"),
    ):
        if not directory.exists():
            continue
        for py in sorted(directory.glob("*.py")):
            if py.name == "__init__.py":
                continue
            if py.stem not in text:
                violations.append(
                    Violation(
                        rule="FEATURE_MAP_STALE",
                        path="docs/FEATURE_MAP.md",
                        line=1,
                        message=f"Module '{label}/{py.name}' is not indexed in docs/FEATURE_MAP.md.",
                        fix=f"Add `{py.stem}` to docs/FEATURE_MAP.md.",
                    )
                )
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip().startswith("|") or line.strip().startswith("| :---") or "| Code Paths |" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 2:
            continue
        for raw_token in re.findall(r"`([^`]+)`", cols[1]):
            for expanded in _expand_brace_path(raw_token):
                cleaned = expanded.rstrip("/")
                if "*" in cleaned:
                    if not any(root.glob(cleaned)):
                        violations.append(
                            Violation(
                                rule="FEATURE_MAP_PHANTOM_PATH",
                                path="docs/FEATURE_MAP.md",
                                line=lineno,
                                message=f"Listed path glob '{expanded}' matches no files on disk.",
                                fix="Update or remove nonexistent paths in docs/FEATURE_MAP.md.",
                            )
                        )
                elif not (root / cleaned).exists():
                    violations.append(
                        Violation(
                            rule="FEATURE_MAP_PHANTOM_PATH",
                            path="docs/FEATURE_MAP.md",
                            line=lineno,
                            message=f"Listed path '{expanded}' does not exist on disk.",
                            fix=f"Remove or fix '{expanded}' in docs/FEATURE_MAP.md.",
                        )
                    )
    return violations


def _check_markdown_links(root: Path) -> List[Violation]:
    skip_dirs = {".git", ".venv", "node_modules", "target", ".pytest_cache", "models", "data"}
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    has_parent_workspace = (root.parent / "ARCHITECTURE.md").exists()
    violations: List[Violation] = []
    for md in sorted(root.rglob("*.md")):
        if any(part in skip_dirs for part in md.parts):
            continue
        rel = _rel(root, md)
        for lineno, line in enumerate(md.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for match in link_re.finditer(line):
                target = match.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_path = target.split("#", 1)[0].strip()
                if not target_path:
                    continue
                if target_path.startswith("../") and not has_parent_workspace:
                    continue
                if not (md.parent / target_path).resolve().exists():
                    violations.append(
                        Violation(
                            rule="BROKEN_DOC_LINK",
                            path=rel,
                            line=lineno,
                            message=f"Broken relative markdown link '{target}'.",
                            fix=f"Fix or remove broken link '{target}' in {rel}.",
                        )
                    )
    return violations


STALE_NAMING_RE = re.compile(
    r"\b(?:processed_v2|build_processed_v2|Friday\s+v2|friday_v2|RESEARCH_AND_EXPERIMENTS\.md|phase1_[a-z0-9_]+|phase2_[a-z0-9_]+)\b",
    re.IGNORECASE,
)


def _check_version_naming_drift(root: Path) -> List[Violation]:
    skip_dirs = {".git", ".venv", "node_modules", "target", ".pytest_cache", "models", "data", "__pycache__"}
    violations: List[Violation] = []
    for ext in ("*.md", "*.yaml", "*.yml", "*.py"):
        for path in sorted(root.rglob(ext)):
            if any(part in skip_dirs for part in path.parts):
                continue
            rel = _rel(root, path)
            if rel == "scripts/lint_guardrails.py":
                continue
            for lineno, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                m = STALE_NAMING_RE.search(line)
                if m:
                    violations.append(
                        Violation(
                            rule="STALE_VERSION_NAMING",
                            path=rel,
                            line=lineno,
                            message=f"Stale naming reference '{m.group(0)}' violates single Friday v1 / processed_v1 convention.",
                            fix="Use `Friday v1`, `data/processed_v1/`, and `build_v5_skydive_scaffold.py`.",
                        )
                    )
    return violations


def run_guardrails(root: Path = ROOT) -> List[Violation]:
    violations: List[Violation] = []
    for path in _iter_python_files(root, SCAN_DIRS):
        violations.extend(_check_file(root, path))
    violations.extend(_check_feature_map(root))
    violations.extend(_check_markdown_links(root))
    violations.extend(_check_version_naming_drift(root))
    return violations


def main() -> int:
    as_json = "--json" in sys.argv[1:]
    violations = run_guardrails(ROOT)
    if as_json:
        print(
            json.dumps(
                {
                    "ok": len(violations) == 0,
                    "count": len(violations),
                    "violations": [asdict(v) for v in violations],
                },
                indent=2,
            )
        )
    else:
        for v in violations:
            print(f"[{v.rule}] {v.path}:{v.line}: {v.message}\n  FIX: {v.fix}")
        print(f"lint_guardrails: {'PASS' if not violations else 'FAIL'} ({len(violations)} violation(s))")
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
