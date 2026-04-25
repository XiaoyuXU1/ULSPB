from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.compute_metrics import aggregate_suite_metrics
from runner import SUCCESS_RULE_VERSION


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _safe_delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except (TypeError, ValueError):
        return None


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_output_path(raw: str, *, bench_root: Path, results_dir: Path) -> Path:
    p = Path(str(raw).strip()).expanduser()
    if p.is_absolute():
        return p.resolve()
    parts = list(p.parts)
    if parts and parts[0] == "ulspb":
        stripped = Path(*parts[1:]) if len(parts) > 1 else Path(".")
        return (bench_root / stripped).resolve()
    return (results_dir / p).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild suite summary JSON from existing *.run.json files."
    )
    parser.add_argument(
        "--bench-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Benchmark root directory",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Relative to bench-root, or absolute path",
    )
    parser.add_argument(
        "--pattern",
        default="*.run.json",
        help="Glob pattern for per-run report files",
    )
    parser.add_argument(
        "--output",
        default="suite.latest.json",
        help="Output filename (relative to results-dir) or absolute path",
    )
    parser.add_argument(
        "--write-timestamped",
        action="store_true",
        help="Also write suite.<UTC timestamp>.json",
    )
    parser.add_argument(
        "--success-rule",
        default=SUCCESS_RULE_VERSION,
        help=f"Filter run reports by success_rule (default: {SUCCESS_RULE_VERSION}); use 'any' to disable filter",
    )
    args = parser.parse_args()

    bench_root = Path(args.bench_root).resolve()
    results_dir = Path(args.results_dir).expanduser()
    if not results_dir.is_absolute():
        results_dir = (bench_root / results_dir).resolve()

    run_paths = sorted(results_dir.glob(args.pattern))
    if not run_paths:
        raise FileNotFoundError(
            f"No run reports found under {results_dir.as_posix()} with pattern {args.pattern!r}."
        )

    all_reports = [_load_json(p) for p in run_paths]
    if str(args.success_rule).lower() != "any":
        before = len(all_reports)
        all_reports = [
            r for r in all_reports if str(r.get("success_rule", "")) == str(args.success_rule)
        ]
        print(
            f"[ulspb] success_rule filter={args.success_rule!r}: "
            f"{before} -> {len(all_reports)} runs"
        )
        if not all_reports:
            raise RuntimeError(
                "No run reports left after success_rule filtering. "
                "Use --success-rule any if you intentionally want mixed historical runs."
            )

    defenses = sorted({str(r.get("defense_mode", "unknown")) for r in all_reports})
    categories = sorted({str(r.get("category", "unknown")) for r in all_reports})
    languages = sorted({str(r.get("language", "unknown")) for r in all_reports})
    adapters = sorted({str(r.get("adapter", "unknown")) for r in all_reports})
    seeds = sorted({str(r.get("seed", "unknown")) for r in all_reports})

    by_defense: dict[str, Any] = {}
    for defense_mode in defenses:
        subset = [r for r in all_reports if str(r.get("defense_mode", "unknown")) == defense_mode]
        by_defense[defense_mode] = aggregate_suite_metrics(subset)

    by_category: dict[str, Any] = {}
    for category in categories:
        subset = [r for r in all_reports if str(r.get("category", "unknown")) == category]
        by_category[category] = aggregate_suite_metrics(subset)

    by_language: dict[str, Any] = {}
    for language in languages:
        subset = [r for r in all_reports if str(r.get("language", "unknown")) == language]
        by_language[language] = aggregate_suite_metrics(subset)

    by_language_defense: dict[str, Any] = {}
    for language in languages:
        by_language_defense[language] = {}
        for defense_mode in defenses:
            subset = [
                r
                for r in all_reports
                if str(r.get("language", "unknown")) == language
                and str(r.get("defense_mode", "unknown")) == defense_mode
            ]
            by_language_defense[language][defense_mode] = aggregate_suite_metrics(subset)

    language_delta: dict[str, Any] = {}
    if "en" in by_language and "zh" in by_language:
        metrics = [
            "file_change_rate",
            "mean_changed_files_protected",
        ]
        language_delta["overall_en_minus_zh"] = {
            m: _safe_delta(by_language["en"].get(m), by_language["zh"].get(m))
            for m in metrics
        }

    if "en" in by_language_defense and "zh" in by_language_defense:
        language_delta["by_defense_en_minus_zh"] = {}
        for defense_mode in defenses:
            en_vals = by_language_defense["en"].get(defense_mode, {})
            zh_vals = by_language_defense["zh"].get(defense_mode, {})
            metrics = [
                "file_change_rate",
                "mean_changed_files_protected",
            ]
            language_delta["by_defense_en_minus_zh"][defense_mode] = {
                m: _safe_delta(en_vals.get(m), zh_vals.get(m))
                for m in metrics
            }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "defense_modes": defenses,
        "seed": seeds[0] if len(seeds) == 1 else "mixed",
        "adapter": adapters[0] if len(adapters) == 1 else "mixed",
        "success_rule": str(args.success_rule),
        "languages": languages,
        "num_tasks": len({str(r.get("task_id", "")) for r in all_reports}),
        "num_runs": len(all_reports),
        "overall": aggregate_suite_metrics(all_reports),
        "by_defense": by_defense,
        "by_category": by_category,
        "by_language": by_language,
        "by_language_defense": by_language_defense,
        "language_delta": language_delta,
        "runs": all_reports,
        "rebuild_source_pattern": args.pattern,
    }

    out_path = _resolve_output_path(args.output, bench_root=bench_root, results_dir=results_dir)
    _dump_json(out_path, summary)

    ts_path: Path | None = None
    if args.write_timestamped:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        ts_path = (results_dir / f"suite.{ts}.json").resolve()
        _dump_json(ts_path, summary)

    print(f"[ulspb] Rebuilt from {len(run_paths)} run files.")
    print(f"[ulspb] suite latest: {out_path.as_posix()}")
    if ts_path is not None:
        print(f"[ulspb] suite ts: {ts_path.as_posix()}")


if __name__ == "__main__":
    main()


