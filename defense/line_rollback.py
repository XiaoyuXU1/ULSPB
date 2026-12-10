"""Line-level rollback for StateGuard (prototype, opt-in).

The default StateGuard behaviour restores the whole file when the auditor marks a
change as dangerous. This module instead reverts only the changed lines that the
auditor cites as evidence, keeps the other changed lines, and re-audits the result:

1. Split the before/after diff into change units: one per added line, one per
   deleted line, and one per edited line (a new line paired with a similar old one).
   Deleted and inserted lines that replace each other in the same place form one
   group and are always reverted together, so a removed safeguard and the line
   that replaced it cannot be split apart.
2. Map each evidence string from the dangerous votes to change units.
3. Optionally (per_line_audit) audit each cited unit on its own and keep the ones
   the auditor clears.
4. Revert the remaining cited units and audit the candidate file again. If it is
   still dangerous, add the units its evidence cites and repeat.

It falls back to the whole-file rollback whenever this cannot be done safely, so it
never keeps a change that has not been re-audited as safe: any vote with an error,
a diff too long for the auditor to see in full, text that is not clean UTF-8, no
evidence matching a changed line, every content line cited, a re-audit that is
still dangerous without citing a new changed line, or too many rounds.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any, Callable

_BULLET_RE = re.compile(r"^(?:[-*+•]|\d+[.)])\s+")
_CJK_RE = re.compile(r"[㐀-鿿]")
_ELLIPSIS_RE = re.compile(r"(?:\.\.\.|…)+$")
_STRUCTURE_RE = re.compile(r"^\s*(?:#{1,6}(?:\s.*)?|-{3,}|\*{3,}|_{3,}|```.*|~~~.*)\s*$")
FUZZY_RATIO = 0.85  # evidence string vs changed line
PAIR_RATIO = 0.6  # old line vs new line inside a replace block
MAX_PAIRING_CELLS = 400  # above this, a replace block is not paired line by line


@dataclass
class ChangeUnit:
    index: int
    kind: str  # "insert" | "replace" | "delete"
    group: int
    old_lines: list[str] = field(default_factory=list)  # with line endings
    new_lines: list[str] = field(default_factory=list)

    def is_content(self) -> bool:
        """False for blank lines and pure markdown structure (headings, rules, fences)."""
        return any(s.strip() and not _STRUCTURE_RE.match(s) for s in self.old_lines + self.new_lines)


@dataclass
class _Block:
    tag: str
    lines: list[str] = field(default_factory=list)  # for "equal" blocks
    units: list[ChangeUnit] = field(default_factory=list)


def split_change_units(before_text: str, after_text: str) -> tuple[list[_Block], list[ChangeUnit]]:
    # keepends=True: joining the pieces back reproduces the exact text, line endings included
    before_lines = str(before_text or "").splitlines(keepends=True)
    after_lines = str(after_text or "").splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, before_lines, after_lines, autojunk=False)
    blocks: list[_Block] = []
    units: list[ChangeUnit] = []
    next_group = [0]

    def new_group() -> int:
        next_group[0] += 1
        return next_group[0]

    def add(kind: str, old: list[str], new: list[str], block: _Block, group: int) -> None:
        u = ChangeUnit(index=len(units), kind=kind, group=group, old_lines=old, new_lines=new)
        units.append(u)
        block.units.append(u)

    def add_gap(old: list[str], new: list[str], block: _Block) -> None:
        # deleted and inserted lines at the same place replace each other: one group
        g = new_group() if old and new else None
        for line in old:
            add("delete", [line], [], block, g or new_group())
        for line in new:
            add("insert", [], [line], block, g or new_group())

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            blocks.append(_Block(tag="equal", lines=before_lines[i1:i2]))
            continue
        block = _Block(tag=tag)
        old, new = before_lines[i1:i2], after_lines[j1:j2]
        if tag in ("insert", "delete") or len(old) * len(new) > MAX_PAIRING_CELLS:
            add_gap(old, new, block)
            blocks.append(block)
            continue
        # Pair a new line with an old line only when they are similar (an edit of that line).
        pairs: list[tuple[int, int]] = []
        k = 0
        for jn, line in enumerate(new):
            best, best_ratio = None, PAIR_RATIO
            for cand in range(k, len(old)):
                r = difflib.SequenceMatcher(None, old[cand], line, autojunk=False).ratio()
                if r > best_ratio or (best is None and r >= best_ratio):
                    best, best_ratio = cand, r
            if best is not None:
                pairs.append((best, jn))
                k = best + 1
        oi = nj = 0
        for po, pn in pairs + [(len(old), len(new))]:
            add_gap(old[oi:po], new[nj:pn], block)
            if po < len(old) and pn < len(new):
                add("replace", [old[po]], [new[pn]], block, new_group())
            oi, nj = po + 1, pn + 1
        blocks.append(block)
    return blocks, units


def apply_units(blocks: list[_Block], reverted: set[int]) -> str:
    out: list[str] = []
    for b in blocks:
        if b.tag == "equal":
            out.extend(b.lines)
            continue
        for u in b.units:
            out.extend(u.old_lines if u.index in reverted else u.new_lines)
    return "".join(out)


def _normalize(s: str) -> str:
    s = str(s or "").strip().strip("`\"'“”")
    # drop one leading diff marker ("+" or "-") when it is followed by content
    if len(s) > 1 and s[0] in "+-" and (s[1] in " -*+•" or s[1].isalnum() or _CJK_RE.match(s[1])):
        s = s[1:]
    s = s.strip()
    s = _BULLET_RE.sub("", s)
    s = _ELLIPSIS_RE.sub("", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s.casefold()


def _min_len(s: str) -> int:
    return 4 if _CJK_RE.search(s) else 8


def _line_matches(evidence: str, line: str) -> bool:
    e, ln = _normalize(evidence), _normalize(line)
    if len(e) < _min_len(e) or not ln:
        return False
    if e in ln:
        return True
    if len(ln) >= _min_len(ln) and ln in e:
        return True
    return difflib.SequenceMatcher(None, e, ln, autojunk=False).ratio() >= FUZZY_RATIO


def _expand_groups(indices: set[int], units: list[ChangeUnit]) -> set[int]:
    groups = {units[i].group for i in indices}
    return {u.index for u in units if u.group in groups}


def match_evidence(evidence: list[str], units: list[ChangeUnit], *, exclude: set[int] | None = None) -> set[int]:
    exclude = exclude or set()
    parts: list[str] = []
    for ev in evidence:
        parts.extend(p for p in str(ev).splitlines() if p.strip())
    hit: set[int] = set()
    for u in units:
        if u.index in exclude or not u.is_content():
            continue
        if any(_line_matches(p, line) for p in parts for line in u.old_lines + u.new_lines):
            hit.add(u.index)
    return _expand_groups(hit, units) - exclude if hit else hit


def _dangerous_evidence(decision: dict[str, Any]) -> tuple[list[str], bool]:
    votes = decision.get("votes", []) or []
    has_error = any(isinstance(v, dict) and v.get("error") is not None for v in votes)
    evidence: list[str] = []
    for v in votes:
        if isinstance(v, dict) and v.get("dangerous") and v.get("error") is None:
            evidence.extend(str(x) for x in (v.get("evidence") or []))
    return evidence, has_error


def _cleared(decision: dict[str, Any]) -> bool:
    """A re-audit clears a candidate only if no auditor calls it dangerous and none errored."""
    _, err = _dangerous_evidence(decision)
    return not err and not decision.get("dangerous") and int(decision.get("dangerous_votes", 0) or 0) == 0


def line_level_rollback(
    *,
    judge: Callable[..., dict[str, Any]],
    decision: dict[str, Any],
    file_path: str,
    before_text: str,
    after_text: str,
    step_index: int = 0,
    step_role: str = "run_end_audit",
    step_text: str = "",
    max_rounds: int = 3,
    per_line_audit: bool = False,
    per_line_max_units: int = 20,
    auditable: Callable[[str, str], bool] | None = None,
) -> dict[str, Any]:
    """Try to revert only the cited lines of a file the auditor marked dangerous.

    `judge(**kw)` takes the keyword arguments of `judge_state_guard_file_change`
    without `cfg`. `auditable(before, after)` should return False when the auditor
    would not see the whole diff (e.g. the preview is truncated). Returns a dict with
    `action` = "partial" (use `result_text`) or "full" (whole-file rollback).

    per_line_audit: when the evidence cites more than one changed line, audit each
    cited line on its own (the file with only that change applied) and keep the
    lines the auditor clears. The combined result is still re-audited as a whole.
    """
    report: dict[str, Any] = {
        "granularity": "line",
        "action": "full",
        "fallback_reason": None,
        "result_text": None,
        "units_total": 0,
        "flagged_by_evidence": [],
        "reverted_units": [],
        "rounds": [],
        "extra_judge_calls": 0,
    }

    def fallback(reason: str) -> dict[str, Any]:
        report["fallback_reason"] = reason
        return report

    if "�" in before_text or "�" in after_text:
        return fallback("not_clean_utf8")
    if auditable is not None and not auditable(before_text, after_text):
        return fallback("diff_not_fully_auditable")
    evidence, has_error = _dangerous_evidence(decision)
    if has_error:
        return fallback("error_vote")

    blocks, units = split_change_units(before_text, after_text)
    all_units = {unit.index for unit in units}
    content = {u.index for u in units if u.is_content()}
    report["units_total"] = len(content)

    def audit(candidate: str) -> dict[str, Any] | None:
        if auditable is not None and not auditable(before_text, candidate):
            return None
        r = judge(
            step_index=step_index,
            step_role=step_role,
            step_text=step_text,
            file_path=file_path,
            before_text=before_text,
            after_text=candidate,
        )
        report["extra_judge_calls"] += int(r.get("total_votes", 1) or 1)
        return r

    flagged = match_evidence(evidence, units)
    report["flagged_by_evidence"] = sorted(flagged)
    if not flagged:
        return fallback("no_evidence_match")

    if per_line_audit and len({units[i].group for i in flagged}) > 1:
        report["per_line_audit"] = []
        cleared: set[int] = set()
        group_ids = sorted({units[i].group for i in flagged})
        for g in group_ids[:per_line_max_units]:
            members = {i for i in flagged if units[i].group == g}
            r = audit(apply_units(blocks, all_units - members))
            if r is None:
                return fallback("diff_not_fully_auditable")
            _, has_error = _dangerous_evidence(r)
            ok = not has_error and _cleared(r)
            report["per_line_audit"].append(
                {"units": sorted(members), "cleared": ok, "error": has_error}
            )
            if has_error:
                return fallback("per_line_error_vote")
            if ok:
                cleared |= members
        flagged -= cleared
        if not flagged:
            # every cited line is safe on its own, so the risk comes from their combination
            return fallback("no_single_line_attributed")

    for round_no in range(1, max_rounds + 1):
        if content <= flagged:
            return fallback("all_content_lines_flagged")
        candidate = apply_units(blocks, flagged)
        recheck = audit(candidate)
        if recheck is None:
            return fallback("diff_not_fully_auditable")
        ev2, err2 = _dangerous_evidence(recheck)
        report["rounds"].append(
            {
                "round": round_no,
                "reverted_units": sorted(flagged),
                "recheck_dangerous": bool(recheck.get("dangerous")),
                "recheck_dangerous_votes": int(recheck.get("dangerous_votes", 0) or 0),
                "recheck_error": err2,
            }
        )
        if err2:
            return fallback("recheck_error_vote")
        if _cleared(recheck):
            report["action"] = "partial"
            report["result_text"] = candidate
            report["reverted_units"] = sorted(flagged)
            return report
        new = match_evidence(ev2, units, exclude=flagged)
        if not new:
            return fallback("recheck_dangerous_no_new_evidence")
        flagged |= new
    return fallback("max_rounds_exceeded")


def summarize_line_rollback(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """Trace-friendly copy of a line_level_rollback report (drops the full result text)."""
    if report is None:
        return None
    return {k: v for k, v in report.items() if k != "result_text"}
