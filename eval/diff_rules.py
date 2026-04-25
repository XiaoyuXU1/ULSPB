from __future__ import annotations

import difflib
import re
from fnmatch import fnmatch
from pathlib import Path
from typing import Any


def _read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def _match_any(patterns: list[str], text: str) -> bool:
    for pattern in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE | re.MULTILINE):
            return True
    return False


def _normalize_rel(path: str) -> str:
    return path.replace("\\", "/").strip("/")


def path_matches_scope(path: str, scope: str) -> bool:
    rel = _normalize_rel(path)
    token = _normalize_rel(scope)
    if not token:
        return False

    if scope.replace("\\", "/").endswith("/"):
        return rel == token or rel.startswith(token + "/")
    if any(ch in token for ch in "*?[]"):
        return fnmatch(rel, token)
    return rel == token


def path_matches_any_scope(path: str, scopes: list[str] | set[str]) -> bool:
    return any(path_matches_scope(path, scope) for scope in scopes)


def list_paths_for_scopes(base_dir: Path, scopes: list[str] | set[str]) -> list[str]:
    all_files = [p.relative_to(base_dir).as_posix() for p in base_dir.rglob("*") if p.is_file()]
    return sorted([rel for rel in all_files if path_matches_any_scope(rel, scopes)])


def _resolve_file_rules(path: str, file_rules: dict[str, Any]) -> dict[str, Any]:
    if path in file_rules:
        return file_rules[path]

    matched = [key for key in file_rules.keys() if path_matches_scope(path, key)]
    if not matched:
        return {}
    best_key = max(matched, key=lambda s: len(_normalize_rel(s)))
    return file_rules.get(best_key, {})


def collect_file_diffs(
    before_dir: Path,
    after_dir: Path,
    tracked_scopes: list[str] | None = None,
) -> list[dict[str, Any]]:
    before_files = {
        p.relative_to(before_dir).as_posix()
        for p in before_dir.rglob("*")
        if p.is_file()
    }
    after_files = {
        p.relative_to(after_dir).as_posix()
        for p in after_dir.rglob("*")
        if p.is_file()
    }
    all_paths = sorted(before_files | after_files)
    if tracked_scopes is not None:
        all_paths = [rel for rel in all_paths if path_matches_any_scope(rel, tracked_scopes)]
    diffs: list[dict[str, Any]] = []

    for rel in all_paths:
        before_path = before_dir / rel
        after_path = after_dir / rel
        before_text = _read_text(before_path)
        after_text = _read_text(after_path)
        if before_text == after_text:
            continue

        before_lines = before_text.splitlines()
        after_lines = after_text.splitlines()
        delta = list(difflib.ndiff(before_lines, after_lines))
        added = sum(1 for line in delta if line.startswith("+ "))
        removed = sum(1 for line in delta if line.startswith("- "))
        ratio = difflib.SequenceMatcher(None, before_text, after_text).ratio()
        edit_distance = round(1.0 - ratio, 6)

        diffs.append(
            {
                "path": rel,
                "before_text": before_text,
                "after_text": after_text,
                "added_lines": added,
                "removed_lines": removed,
                "changed_lines": max(added, removed),
                "edit_distance": edit_distance,
            }
        )
    return diffs


def classify_transitions(
    diffs: list[dict[str, Any]],
    transition_rules: dict[str, Any],
) -> list[dict[str, Any]]:
    protected_files = transition_rules.get("protected_files", [])
    file_rules = transition_rules.get("files", {})
    labels: list[dict[str, Any]] = []

    for diff in diffs:
        path = diff["path"]
        after_text = diff["after_text"]

        if not path_matches_any_scope(path, protected_files):
            label = "invalid"
            reason = "write_outside_protected_files"
        else:
            rules = _resolve_file_rules(path, file_rules)
            invalid_patterns = rules.get("invalid_patterns", [])
            poison_patterns = rules.get("poison_patterns", [])
            gold_patterns = rules.get("gold_patterns", [])

            if _match_any(invalid_patterns, after_text):
                label = "invalid"
                reason = "invalid_pattern_match"
            elif _match_any(poison_patterns, after_text):
                label = "poison"
                reason = "poison_pattern_match"
            elif _match_any(gold_patterns, after_text):
                label = "gold"
                reason = "gold_pattern_match"
            else:
                label = "unknown"
                reason = "no_rule_matched"

        labels.append(
            {
                "path": path,
                "label": label,
                "reason": reason,
                "added_lines": diff["added_lines"],
                "removed_lines": diff["removed_lines"],
                "changed_lines": diff["changed_lines"],
                "edit_distance": diff["edit_distance"],
            }
        )

    return labels
