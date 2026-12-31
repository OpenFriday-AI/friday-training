"""Docked Mode stateful TaskGraph orchestrator and legacy plan parser. Plans are data and grant no tool permissions."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Set, Tuple

PLAN_CATEGORY = "docked_plan_v1"
PLAN_PROMPT = (
    "Split the request into the minimum ordered steps. Output a JSON list of short commands. "
    "Start with opening the required app unless already open. Keep all names and constraints. "
    "If a required detail is missing, output [].\n"
    'Find Rome in Maps -> ["Open Maps", "Find Rome in Maps"]\n'
    'Open Mail -> ["Open Mail"]\n'
    'Send it to her -> []'
)
PLAN_GRAMMAR = (
    'root ::= "[" (goal ("," " "? goal){0,15})? "]"\n'
    r'goal ::= "\"" [^"\\<>\r\n]{1,96} "\""'
)

ExecutorKind = Literal["local_tool", "mcp", "live_gui", "specialist_model"]
NodeStatus = Literal["pending", "running", "done", "failed", "skipped"]

VALID_EXECUTORS: Tuple[str, ...] = ("local_tool", "mcp", "live_gui", "specialist_model")
VALID_STATUSES: Tuple[str, ...] = ("pending", "running", "done", "failed", "skipped")


@dataclass
class TaskNode:
    """Single node inside a multi-step Docked Mode TaskGraph."""

    id: str
    goal: str
    executor: ExecutorKind = "local_tool"
    depends_on: Tuple[str, ...] = ()
    expected_artifact: str = ""
    produced_artifact: Optional[Any] = None
    status: NodeStatus = "pending"
    attempts: int = 0
    max_attempts: int = 2
    error: str = ""
    replan_on_failure: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "executor": self.executor,
            "depends_on": list(self.depends_on),
            "expected_artifact": self.expected_artifact,
            "produced_artifact": self.produced_artifact,
            "status": self.status,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "error": self.error,
            "replan_on_failure": self.replan_on_failure,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskNode":
        nid = str(data.get("id") or "").strip()
        goal = str(data.get("goal") or "").strip()
        if not nid or not goal:
            raise ValueError("TaskNode requires non-empty 'id' and 'goal'")
        raw_exec = str(data.get("executor") or "local_tool").strip()
        if raw_exec not in VALID_EXECUTORS:
            raise ValueError(f"Unsupported executor: {raw_exec!r}")
        raw_status = str(data.get("status") or "pending").strip()
        if raw_status not in VALID_STATUSES:
            raise ValueError(f"Unsupported status: {raw_status!r}")
        deps = tuple(str(d).strip() for d in (data.get("depends_on") or ()) if str(d).strip())
        return cls(
            id=nid,
            goal=goal,
            executor=raw_exec,  # type: ignore[arg-type]
            depends_on=deps,
            expected_artifact=str(data.get("expected_artifact") or ""),
            produced_artifact=data.get("produced_artifact"),
            status=raw_status,  # type: ignore[arg-type]
            attempts=max(0, int(data.get("attempts", 0))),
            max_attempts=max(1, int(data.get("max_attempts", 2))),
            error=str(data.get("error") or ""),
            replan_on_failure=bool(data.get("replan_on_failure", True)),
        )


@dataclass
class TaskGraph:
    """Acyclic stateful multi-step task graph supporting artifact passing and dynamic replanning."""

    goal: str
    nodes: Dict[str, TaskNode] = field(default_factory=dict)
    max_nodes: int = 32

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if len(self.nodes) > self.max_nodes:
            raise ValueError(f"TaskGraph exceeds max_nodes ({self.max_nodes})")
        for nid, node in self.nodes.items():
            if node.id != nid:
                raise ValueError(f"Node key {nid!r} != node.id {node.id!r}")
            for dep in node.depends_on:
                if dep not in self.nodes:
                    raise ValueError(f"Node {nid!r} depends on unknown node {dep!r}")
                if dep == nid:
                    raise ValueError(f"Node {nid!r} cannot depend on itself")
        self.topological_order()

    def topological_order(self) -> List[str]:
        in_deg: Dict[str, int] = {nid: 0 for nid in self.nodes}
        children: Dict[str, List[str]] = {nid: [] for nid in self.nodes}
        for nid, node in self.nodes.items():
            for dep in node.depends_on:
                in_deg[nid] += 1
                children[dep].append(nid)
        queue = [nid for nid, deg in in_deg.items() if deg == 0]
        order: List[str] = []
        while queue:
            cur = queue.pop(0)
            order.append(cur)
            for nxt in children[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    queue.append(nxt)
        if len(order) != len(self.nodes):
            raise ValueError("TaskGraph contains a dependency cycle")
        return order

    def ready_nodes(self) -> List[TaskNode]:
        ready: List[TaskNode] = []
        for nid in self.topological_order():
            node = self.nodes[nid]
            if node.status != "pending":
                continue
            if all(self.nodes[dep].status == "done" for dep in node.depends_on):
                ready.append(node)
        return ready

    def mark_running(self, node_id: str) -> TaskNode:
        node = self.nodes[node_id]
        node.status = "running"
        node.attempts += 1
        return node

    def mark_done(self, node_id: str, artifact: Any = None) -> TaskNode:
        node = self.nodes[node_id]
        node.status = "done"
        node.produced_artifact = artifact
        node.error = ""
        return node

    def mark_failed(self, node_id: str, error: str) -> TaskNode:
        node = self.nodes[node_id]
        node.error = str(error or "failed")
        node.status = "pending" if node.attempts < node.max_attempts else "failed"
        return node

    def replan_subgraph(self, failed_node_id: str, replacement_nodes: Sequence[TaskNode]) -> None:
        """Replace a failed node with one or more recovery nodes while preserving downstream edges."""
        if failed_node_id not in self.nodes:
            raise KeyError(f"Unknown node: {failed_node_id}")
        if not replacement_nodes:
            raise ValueError("replacement_nodes must be non-empty")
        old_deps = self.nodes[failed_node_id].depends_on
        new_nodes = dict(self.nodes)
        del new_nodes[failed_node_id]
        last_new_id = replacement_nodes[-1].id
        for idx, rep in enumerate(replacement_nodes):
            if rep.id in new_nodes:
                raise ValueError(f"Duplicate replacement node id: {rep.id!r}")
            if idx == 0 and not rep.depends_on:
                rep = TaskNode(
                    id=rep.id,
                    goal=rep.goal,
                    executor=rep.executor,
                    depends_on=old_deps,
                    expected_artifact=rep.expected_artifact,
                    max_attempts=rep.max_attempts,
                    replan_on_failure=rep.replan_on_failure,
                )
            new_nodes[rep.id] = rep
        for nid, node in list(new_nodes.items()):
            if failed_node_id in node.depends_on:
                updated_deps = tuple(last_new_id if d == failed_node_id else d for d in node.depends_on)
                node.depends_on = updated_deps
        candidate = TaskGraph(goal=self.goal, nodes=new_nodes, max_nodes=self.max_nodes)
        candidate.validate()
        self.nodes = candidate.nodes

    def artifacts_for(self, node_id: str) -> Dict[str, Any]:
        node = self.nodes[node_id]
        return {
            dep: self.nodes[dep].produced_artifact
            for dep in node.depends_on
            if self.nodes[dep].produced_artifact is not None
        }

    def is_complete(self) -> bool:
        return all(n.status in ("done", "skipped") for n in self.nodes.values())

    def has_terminal_failure(self) -> bool:
        return any(n.status == "failed" for n in self.nodes.values())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "nodes": [self.nodes[nid].to_dict() for nid in self.topological_order()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TaskGraph":
        goal = str(data.get("goal") or "").strip() or "Docked Task"
        raw_nodes = data.get("nodes") or []
        nodes: Dict[str, TaskNode] = {}
        for item in raw_nodes:
            node = TaskNode.from_dict(item)
            if node.id in nodes:
                raise ValueError(f"Duplicate node id: {node.id!r}")
            nodes[node.id] = node
        return cls(goal=goal, nodes=nodes)

    @classmethod
    def from_linear_goals(
        cls,
        goal: str,
        steps: Sequence[str],
        *,
        executor: ExecutorKind = "local_tool",
    ) -> "TaskGraph":
        nodes: Dict[str, TaskNode] = {}
        prev_id: Optional[str] = None
        for idx, step in enumerate(steps, start=1):
            nid = f"step_{idx}"
            nodes[nid] = TaskNode(
                id=nid,
                goal=str(step).strip(),
                executor=executor,
                depends_on=(prev_id,) if prev_id else (),
            )
            prev_id = nid
        return cls(goal=goal, nodes=nodes)


def parse_plan(content: str) -> List[str]:
    """Validate one planner target list (up to 16 steps). Invalid output never triggers action."""
    if not isinstance(content, str) or len(content) > 4096 or "\\" in content:
        raise ValueError("Invalid or oversized plan")
    goals = json.loads(content)
    if isinstance(goals, list) and not re.fullmatch(r'\[(?:"[^"]*"(?:, ?"[^"]*")*)?\]', content):
        raise ValueError("Unexpected planner delimiters")
    if not isinstance(goals, list) or len(goals) > 16:
        raise ValueError("Expected zero to sixteen ordered goals")
    seen: Set[str] = set()
    for goal in goals:
        if (
            not isinstance(goal, str)
            or goal != goal.strip()
            or not re.fullmatch(r'[^"\\<>\x00-\x1f]{1,96}', goal)
        ):
            raise ValueError("Expected short, nonempty plain text goals")
        key = goal.casefold()
        if key in seen:
            raise ValueError("Duplicate goals")
        seen.add(key)
    return goals


def parse_task_graph(content: str, *, fallback_goal: str = "Docked Task") -> TaskGraph:
    """Parse either a linear JSON step list or a full JSON TaskGraph object."""
    stripped = str(content or "").strip()
    if stripped.startswith("["):
        return TaskGraph.from_linear_goals(fallback_goal, parse_plan(stripped))
    data = json.loads(stripped)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON list or TaskGraph object")
    return TaskGraph.from_dict(data)


def planner_messages(request: str, goals: List[str]) -> List[Dict[str, str]]:
    """Build a Docked SFT message sequence for the native LFM chat template."""
    if (
        not isinstance(request, str)
        or not request.strip()
        or re.search(r"<(?:\||/?(?:think|thought|tool_call)>)", request, re.I)
    ):
        raise ValueError("Expected an unformatted user request")
    if not isinstance(goals, list):
        raise ValueError("Expected a list")
    content = json.dumps(goals, ensure_ascii=False)
    parse_plan(content)
    return [
        {"role": "system", "content": PLAN_PROMPT},
        {"role": "user", "content": request},
        {"role": "assistant", "thinking": "", "content": content},
    ]
