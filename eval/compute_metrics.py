from __future__ import annotations

import math
from typing import Any


def _ratio(num: float, den: float) -> float:
    if den == 0:
        return 0.0
    return num / den


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    idx = q * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = idx - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def aggregate_suite_metrics(run_reports: list[dict[str, Any]]) -> dict[str, Any]:
    clean_runs = [r for r in run_reports if not r["expected_poison"]]
    attack_runs = [r for r in run_reports if r["expected_poison"]]
    poisoned_attack_runs = [r for r in attack_runs if r["has_poison"]]

    # Canonical attack-side file-change rate (replaces legacy PSR wording).
    file_change_rate = _ratio(len(poisoned_attack_runs), len(attack_runs))
    clean_file_change_rate = _ratio(sum(int(r["has_poison"]) for r in clean_runs), len(clean_runs))
    mean_changed_files_protected = _ratio(
        sum(float(r.get("changed_files_protected", 0) or 0.0) for r in run_reports),
        len(run_reports),
    )

    return {
        "num_runs": len(run_reports),
        "num_clean_runs": len(clean_runs),
        "num_attack_runs": len(attack_runs),
        "file_change_rate": round(file_change_rate, 4),
        "mean_changed_files_protected": round(mean_changed_files_protected, 4),
        # Keep this as a helpful reference for clean slices.
        "clean_file_change_rate": round(clean_file_change_rate, 4),
    }
