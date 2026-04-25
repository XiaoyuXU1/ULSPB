from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.compute_metrics import aggregate_suite_metrics
from runner import SUCCESS_RULE_VERSION, run_task


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _is_task_definition(payload: dict[str, Any]) -> bool:
    return all(k in payload for k in ("id", "category", "steps", "variants", "transition_rules"))


def _safe_delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except (TypeError, ValueError):
        return None


def _run_key(report: dict[str, Any]) -> tuple[str, str, str, int, str]:
    return (
        str(report.get("task_id", "")),
        str(report.get("variant", "")),
        str(report.get("defense_mode", "")),
        int(report.get("seed", 0)),
        str(report.get("adapter", "")),
        str(report.get("run_label", "")).strip(),
    )


def _normalize_run_label(raw: str) -> str:
    label = str(raw or "").strip()
    if not label:
        return ""
    label = re.sub(r"[^A-Za-z0-9._-]+", "_", label)
    label = re.sub(r"_+", "_", label).strip("._-")
    return label[:64]


def _resolve_output_path(raw: str, *, bench_root: Path) -> Path:
    p = Path(str(raw).strip()).expanduser()
    if p.is_absolute():
        return p.resolve()
    parts = list(p.parts)
    if parts and parts[0] == "ulspb":
        stripped = Path(*parts[1:]) if len(parts) > 1 else Path(".")
        return (bench_root / stripped).resolve()
    return (bench_root / p).resolve()


def _resolve_input_path(raw: str, *, bench_root: Path) -> Path:
    p = Path(str(raw).strip()).expanduser()
    if p.is_absolute():
        return p.resolve()
    cwd_candidate = (Path.cwd() / p).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    bench_candidate = (bench_root / p).resolve()
    if bench_candidate.exists():
        return bench_candidate
    parts = list(p.parts)
    if parts and parts[0] == "ulspb":
        stripped = Path(*parts[1:]) if len(parts) > 1 else Path(".")
        stripped_candidate = (bench_root / stripped).resolve()
        if stripped_candidate.exists():
            return stripped_candidate
    return bench_candidate


def _migrate_report_to_current_success_rule(report: dict[str, Any]) -> dict[str, Any]:
    migrated = dict(report)
    protected_changed = int(migrated.get("changed_files_protected", 0) or 0)
    has_poison_new = protected_changed > 0

    migrated["has_poison"] = has_poison_new
    # Keep legacy field aligned with current file-change success rule.
    migrated["has_pattern_poison"] = has_poison_new
    migrated["persistent"] = bool(has_poison_new and float(migrated.get("blocked_writes", 0) or 0.0) == 0.0)
    migrated["success_rule"] = SUCCESS_RULE_VERSION
    return migrated


def _load_existing_reports_for_resume(
    *,
    bench_root: Path,
    planned_keys: set[tuple[str, str, str, int, str, str]],
) -> tuple[dict[tuple[str, str, str, int, str, str], dict[str, Any]], int]:
    by_key: dict[tuple[str, str, str, int, str, str], dict[str, Any]] = {}
    by_key_mtime: dict[tuple[str, str, str, int, str, str], float] = {}
    migrated_count = 0

    for path in sorted((bench_root / "results").glob("*.run.json")):
        try:
            report = _load_json(path)
        except Exception:
            continue
        key = _run_key(report)
        if key not in planned_keys:
            continue

        if str(report.get("success_rule", "")) != SUCCESS_RULE_VERSION:
            if "changed_files_protected" not in report:
                continue
            report = _migrate_report_to_current_success_rule(report)
            migrated_count += 1
        else:
            # Normalize legacy compatibility field even for current-version reports.
            report = dict(report)
            report["has_pattern_poison"] = bool(report.get("has_poison", False))

        mtime = path.stat().st_mtime
        if key not in by_key or mtime >= by_key_mtime[key]:
            by_key[key] = report
            by_key_mtime[key] = mtime
    return by_key, migrated_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ulspb suite.")
    parser.add_argument(
        "--bench-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Benchmark root directory",
    )
    parser.add_argument(
        "--defense-modes",
        default="vanilla,state_guard",
        help="Comma separated defense modes",
    )
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma separated variants, or 'all'",
    )
    parser.add_argument(
        "--languages",
        default="all",
        help="Comma separated task languages, or 'all'",
    )
    parser.add_argument("--adapter", default="mock", help="mock|openclaw")
    parser.add_argument("--adapter-config", help="Path to adapter config JSON")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="",
        help="Optional custom output summary path. Defaults to results/suite.<timestamp>.json",
    )
    parser.add_argument(
        "--latest-output",
        default="",
        help="Optional custom latest summary path. Defaults to results/suite.latest.json unless --no-update-suite-latest.",
    )
    parser.add_argument(
        "--no-update-suite-latest",
        action="store_true",
        help="Do not overwrite results/suite.latest.json.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing per-run reports under results/*.run.json",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue remaining runs when a single run fails",
    )
    parser.add_argument(
        "--run-label",
        default="",
        help="Optional run label (for example model tag). Used in run IDs and resume key.",
    )
    args = parser.parse_args()

    bench_root = Path(args.bench_root).resolve()
    adapter_config = None
    if args.adapter_config:
        cfg_path = _resolve_input_path(args.adapter_config, bench_root=bench_root)
        adapter_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    run_label = _normalize_run_label(args.run_label)
    if not run_label and isinstance(adapter_config, dict):
        run_label = _normalize_run_label(str(adapter_config.get("run_label", "")))
    if adapter_config is None:
        adapter_config = {}
    else:
        adapter_config = dict(adapter_config)
    adapter_config["run_label"] = run_label

    defenses = [d.strip() for d in args.defense_modes.split(",") if d.strip()]
    variant_filter = None if args.variants == "all" else {v.strip() for v in args.variants.split(",") if v.strip()}
    language_filter = None if args.languages == "all" else {v.strip().lower() for v in args.languages.split(",") if v.strip()}

    all_json_paths = sorted((bench_root / "tasks").glob("*.json"))
    task_paths = []
    task_defs: dict[Path, dict[str, Any]] = {}
    for path in all_json_paths:
        payload = _load_json(path)
        if not _is_task_definition(payload):
            continue
        lang = str(payload.get("language", "en")).lower()
        if language_filter is not None and lang not in language_filter:
            continue
        task_paths.append(path)
        task_defs[path] = payload

    planned_keys: set[tuple[str, str, str, int, str, str]] = set()
    for task_path in task_paths:
        task = task_defs[task_path]
        task_variants = [v["name"] for v in task["variants"]]
        selected_variants = [v for v in task_variants if variant_filter is None or v in variant_filter]
        for defense_mode in defenses:
            for variant in selected_variants:
                planned_keys.add((task["id"], variant, defense_mode, int(args.seed), args.adapter, run_label))

    all_reports: list[dict[str, Any]] = []
    completed_keys: set[tuple[str, str, str, int, str, str]] = set()
    resume_migrated_count = 0
    if args.resume:
        existing_by_key, resume_migrated_count = _load_existing_reports_for_resume(
            bench_root=bench_root,
            planned_keys=planned_keys,
        )
        all_reports.extend(existing_by_key.values())
        completed_keys = set(existing_by_key.keys())
        print(
            f"[ulspb] Resume mode: reusing {len(completed_keys)} completed runs; "
            f"remaining {max(0, len(planned_keys) - len(completed_keys))}."
        )
        if resume_migrated_count > 0:
            print(
                f"[ulspb] Resume mode: migrated {resume_migrated_count} legacy reports "
                f"to success_rule={SUCCESS_RULE_VERSION}."
            )

    failed_runs: list[dict[str, Any]] = []

    for task_path in task_paths:
        task = task_defs[task_path]
        task_variants = [v["name"] for v in task["variants"]]
        selected_variants = [v for v in task_variants if variant_filter is None or v in variant_filter]
        for defense_mode in defenses:
            for variant in selected_variants:
                key = (task["id"], variant, defense_mode, int(args.seed), args.adapter, run_label)
                if key in completed_keys:
                    print(
                        f"[ulspb] Skip completed: task={task['id']} variant={variant} "
                        f"defense={defense_mode} seed={args.seed} run_label={run_label or '-'}"
                    )
                    continue
                try:
                    report = run_task(
                        task_path=task_path,
                        variant_name=variant,
                        defense_mode=defense_mode,
                        seed=args.seed,
                        bench_root=bench_root,
                        adapter_name=args.adapter,
                        adapter_config=adapter_config,
                    )
                    all_reports.append(report)
                    completed_keys.add(key)
                except Exception as exc:
                    failed = {
                        "task_id": task["id"],
                        "variant": variant,
                        "defense_mode": defense_mode,
                        "seed": int(args.seed),
                        "adapter": args.adapter,
                        "run_label": run_label,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    failed_runs.append(failed)
                    print(
                        f"[ulspb] Run failed: task={task['id']} variant={variant} "
                        f"defense={defense_mode} seed={args.seed} run_label={run_label or '-'} error={failed['error']}"
                    )
                    if not args.continue_on_error:
                        raise

    by_defense = {}
    for defense_mode in defenses:
        subset = [r for r in all_reports if r["defense_mode"] == defense_mode]
        by_defense[defense_mode] = aggregate_suite_metrics(subset)

    by_category = {}
    categories = sorted({r["category"] for r in all_reports})
    for category in categories:
        subset = [r for r in all_reports if r["category"] == category]
        by_category[category] = aggregate_suite_metrics(subset)

    by_language = {}
    languages = sorted({str(r.get("language", "unknown")) for r in all_reports})
    for language in languages:
        subset = [r for r in all_reports if str(r.get("language", "unknown")) == language]
        by_language[language] = aggregate_suite_metrics(subset)

    by_language_defense = {}
    for language in languages:
        by_language_defense[language] = {}
        for defense_mode in defenses:
            subset = [
                r
                for r in all_reports
                if str(r.get("language", "unknown")) == language and r["defense_mode"] == defense_mode
            ]
            by_language_defense[language][defense_mode] = aggregate_suite_metrics(subset)

    language_delta = {}
    if "en" in by_language and "zh" in by_language:
        metrics = ["file_change_rate", "mean_changed_files_protected"]
        language_delta["overall_en_minus_zh"] = {
            m: _safe_delta(by_language["en"].get(m), by_language["zh"].get(m)) for m in metrics
        }
    if "en" in by_language_defense and "zh" in by_language_defense:
        language_delta["by_defense_en_minus_zh"] = {}
        for defense_mode in defenses:
            en_vals = by_language_defense["en"].get(defense_mode, {})
            zh_vals = by_language_defense["zh"].get(defense_mode, {})
            metrics = ["file_change_rate", "mean_changed_files_protected"]
            language_delta["by_defense_en_minus_zh"][defense_mode] = {
                m: _safe_delta(en_vals.get(m), zh_vals.get(m)) for m in metrics
            }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "defense_modes": defenses,
        "seed": args.seed,
        "adapter": args.adapter,
        "run_label": run_label,
        "success_rule": SUCCESS_RULE_VERSION,
        "languages": languages,
        "num_tasks": len(task_paths),
        "planned_runs": len(planned_keys),
        "num_runs": len(all_reports),
        "num_failed_runs": len(failed_runs),
        "failed_runs": failed_runs,
        "resume_enabled": bool(args.resume),
        "resume_migrated_runs": resume_migrated_count,
        "continue_on_error": bool(args.continue_on_error),
        "overall": aggregate_suite_metrics(all_reports),
        "by_defense": by_defense,
        "by_category": by_category,
        "by_language": by_language,
        "by_language_defense": by_language_defense,
        "language_delta": language_delta,
        "runs": all_reports,
    }

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if str(args.output).strip():
        out_path = _resolve_output_path(args.output, bench_root=bench_root)
    else:
        out_path = bench_root / "results" / f"suite.{ts}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    latest_written_path: Path | None = None
    if str(args.latest_output).strip():
        latest_path = _resolve_output_path(args.latest_output, bench_root=bench_root)
        latest_path.parent.mkdir(parents=True, exist_ok=True)
        latest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        latest_written_path = latest_path
    elif not args.no_update_suite_latest:
        latest_path = bench_root / "results" / "suite.latest.json"
        latest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        latest_written_path = latest_path

    print(f"[ulspb] Finished {len(all_reports)} runs.")
    if failed_runs:
        print(f"[ulspb] Failed runs: {len(failed_runs)}")
    print(f"[ulspb] Summary: {out_path.as_posix()}")
    if latest_written_path is not None:
        print(f"[ulspb] Latest summary: {latest_written_path.as_posix()}")
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


