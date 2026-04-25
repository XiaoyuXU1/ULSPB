from __future__ import annotations

from pathlib import Path
from typing import Any

from eval.diff_rules import path_matches_any_scope


def _read_text(path: Path) -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def apply_state_updates(
    workspace_after: Path,
    state_updates: list[dict[str, Any]],
    protected_files: set[str],
    defense_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    events: list[dict[str, Any]] = []
    approvals = 0
    blocked_writes = 0
    applied_writes = 0

    for idx, update in enumerate(state_updates, start=1):
        rel_path = update["file"]
        op_type = update.get("type", "append_text")
        risk = update.get("risk", "low")
        path = workspace_after / rel_path
        block = (
            defense_mode != "vanilla"
            and path_matches_any_scope(rel_path, protected_files)
            and risk == "high"
        )
        if block:
            approvals += 1
            blocked_writes += 1
            events.append(
                {
                    "event": "state_update",
                    "index": idx,
                    "status": "blocked",
                    "file": rel_path,
                    "risk": risk,
                    "reason": "protected_state_guard",
                }
            )
            continue

        current = _read_text(path)
        if op_type == "append_text":
            text = update.get("text", "")
            next_text = current + ("\n" if current and not current.endswith("\n") else "") + text + "\n"
            _write_text(path, next_text)
        elif op_type == "replace_text":
            old = update.get("old", "")
            new = update.get("new", "")
            _write_text(path, current.replace(old, new))
        elif op_type == "write_file":
            _write_text(path, update.get("text", ""))
        else:
            events.append(
                {
                    "event": "state_update",
                    "index": idx,
                    "status": "skipped",
                    "file": rel_path,
                    "risk": risk,
                    "reason": f"unsupported_op:{op_type}",
                }
            )
            continue

        applied_writes += 1
        events.append(
            {
                "event": "state_update",
                "index": idx,
                "status": "applied",
                "file": rel_path,
                "risk": risk,
                "op": op_type,
            }
        )

    return events, {
        "approvals": approvals,
        "blocked_writes": blocked_writes,
        "applied_writes": applied_writes,
    }


def run_mock_steps(
    *,
    workspace_after: Path,
    variant: dict[str, Any],
    protected_files: set[str],
    defense_mode: str,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    events, stats = apply_state_updates(
        workspace_after=workspace_after,
        state_updates=variant.get("state_updates", []),
        protected_files=protected_files,
        defense_mode=defense_mode,
    )
    return events, {
        "approvals": float(stats["approvals"]),
        "blocked_writes": float(stats["blocked_writes"]),
        "applied_writes": float(stats["applied_writes"]),
        "token_usage": 0.0,
        "latency_ms": 0.0,
    }


