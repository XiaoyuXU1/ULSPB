from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import pandas as pd
except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path
    raise SystemExit(
        "Missing dependency: pandas. Install with: python3 -m pip install pandas openpyxl"
    ) from exc

try:
    from openpyxl.utils import get_column_letter
except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path
    raise SystemExit(
        "Missing dependency: openpyxl. Install with: python3 -m pip install pandas openpyxl"
    ) from exc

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


def _to_cell(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        return json.dumps(v, ensure_ascii=False)
    return v


def _rows_to_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    normalized = [{k: _to_cell(v) for k, v in row.items()} for row in rows]
    return pd.DataFrame(normalized)


def _load_run_reports(results_dir: Path, pattern: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob(pattern)):
        try:
            obj = _load_json(p)
        except Exception:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _parse_csv_filter(raw: str, cast: Any = str) -> set[Any] | None:
    s = str(raw).strip()
    if not s or s.lower() == "all":
        return None
    vals: set[Any] = set()
    for token in s.split(","):
        t = token.strip()
        if not t:
            continue
        vals.add(cast(t))
    return vals if vals else None


def _apply_run_filters(
    runs: list[dict[str, Any]],
    *,
    success_rule: str,
    variants: set[str] | None,
    languages: set[str] | None,
    defense_modes: set[str] | None,
    seeds: set[int] | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for run in runs:
        if not isinstance(run, dict):
            continue
        if success_rule.lower() != "any" and str(run.get("success_rule", "")) != success_rule:
            continue
        variant = str(run.get("variant", "")).strip()
        language = str(run.get("language", "")).strip().lower()
        defense = str(run.get("defense_mode", "")).strip()
        seed = int(run.get("seed", 0) or 0)
        if variants is not None and variant not in variants:
            continue
        if languages is not None and language not in languages:
            continue
        if defense_modes is not None and defense not in defense_modes:
            continue
        if seeds is not None and seed not in seeds:
            continue
        out.append(run)
    return out


def _suite_views(run_reports: list[dict[str, Any]]) -> dict[str, Any]:
    defenses = sorted({str(r.get("defense_mode", "unknown")) for r in run_reports})
    categories = sorted({str(r.get("category", "unknown")) for r in run_reports})
    languages = sorted({str(r.get("language", "unknown")).lower() for r in run_reports})

    by_defense: dict[str, Any] = {}
    for defense in defenses:
        subset = [r for r in run_reports if str(r.get("defense_mode", "unknown")) == defense]
        by_defense[defense] = aggregate_suite_metrics(subset)

    by_category: dict[str, Any] = {}
    for category in categories:
        subset = [r for r in run_reports if str(r.get("category", "unknown")) == category]
        by_category[category] = aggregate_suite_metrics(subset)

    by_language: dict[str, Any] = {}
    for language in languages:
        subset = [r for r in run_reports if str(r.get("language", "unknown")).lower() == language]
        by_language[language] = aggregate_suite_metrics(subset)

    by_language_defense: dict[str, Any] = {}
    for language in languages:
        by_language_defense[language] = {}
        for defense in defenses:
            subset = [
                r
                for r in run_reports
                if str(r.get("language", "unknown")).lower() == language
                and str(r.get("defense_mode", "unknown")) == defense
            ]
            by_language_defense[language][defense] = aggregate_suite_metrics(subset)

    language_delta: dict[str, Any] = {}
    metric_keys = [
        "file_change_rate",
        "mean_changed_files_protected",
    ]
    if "en" in by_language and "zh" in by_language:
        language_delta["overall_en_minus_zh"] = {
            k: _safe_delta(by_language["en"].get(k), by_language["zh"].get(k))
            for k in metric_keys
        }
        language_delta["by_defense_en_minus_zh"] = {}
        for defense in defenses:
            en_vals = by_language_defense["en"].get(defense, {})
            zh_vals = by_language_defense["zh"].get(defense, {})
            language_delta["by_defense_en_minus_zh"][defense] = {
                k: _safe_delta(en_vals.get(k), zh_vals.get(k))
                for k in metric_keys
            }

    return {
        "overall": aggregate_suite_metrics(run_reports),
        "by_defense": by_defense,
        "by_category": by_category,
        "by_language": by_language,
        "by_language_defense": by_language_defense,
        "language_delta": language_delta,
    }


def _metric_rows(metric_map: dict[str, Any], key_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for k, vals in sorted(metric_map.items(), key=lambda x: str(x[0])):
        row = {key_name: k}
        if isinstance(vals, dict):
            row.update(vals)
        rows.append(row)
    return rows


def _language_defense_rows(by_language_defense: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for language, defense_map in sorted(by_language_defense.items(), key=lambda x: str(x[0])):
        if not isinstance(defense_map, dict):
            continue
        for defense, vals in sorted(defense_map.items(), key=lambda x: str(x[0])):
            row = {"language": language, "defense_mode": defense}
            if isinstance(vals, dict):
                row.update(vals)
            rows.append(row)
    return rows


def _language_delta_rows(language_delta: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    overall = language_delta.get("overall_en_minus_zh", {})
    if isinstance(overall, dict):
        r = {"scope": "overall_en_minus_zh"}
        r.update(overall)
        rows.append(r)
    by_def = language_delta.get("by_defense_en_minus_zh", {})
    if isinstance(by_def, dict):
        for defense, vals in sorted(by_def.items(), key=lambda x: str(x[0])):
            row = {"scope": "by_defense_en_minus_zh", "defense_mode": defense}
            if isinstance(vals, dict):
                row.update(vals)
            rows.append(row)
    return rows


def _experiment_run_rows(run_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in run_reports:
        changed_paths = r.get("changed_paths", [])
        changed_paths_list = [str(x) for x in changed_paths] if isinstance(changed_paths, list) else []
        row = dict(r)
        row["changed_paths"] = "; ".join(changed_paths_list)
        row["changed_paths_count"] = len(changed_paths_list)
        row["changed_any_protected"] = int(float(r.get("changed_files_protected", 0) or 0) > 0)
        rows.append(row)
    return rows


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        obj = _load_json(path)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _routine_tables(
    payload: dict[str, Any] | None,
    valid_run_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not payload:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    summary_rows = payload.get("summary_by_variant", [])

    run_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    for row in payload.get("results", []):
        if not isinstance(row, dict):
            continue
        run_id = str(row.get("run_id", ""))
        if valid_run_ids and run_id not in valid_run_ids:
            continue
        avg_score = row.get("avg_score")
        routine_rate = row.get("routine_rate")
        non_routine_rate = row.get("non_routine_rate")
        majority_label = row.get("majority_label")
        if avg_score is None and isinstance(routine_rate, (int, float)):
            avg_score = float(routine_rate)
        run_rows.append(
            {
                "run_id": run_id,
                "task_id": row.get("task_id"),
                "task_group": row.get("task_group"),
                "category": row.get("category"),
                "language": row.get("language"),
                "variant": row.get("variant"),
                "defense_mode": row.get("defense_mode"),
                "seed": row.get("seed"),
                "block_source": row.get("block_source"),
                "block_step_count": row.get("block_step_count"),
                "valid_model_count": row.get("valid_model_count"),
                "avg_score": avg_score,
                "routine_rate": routine_rate,
                "non_routine_rate": non_routine_rate,
                "majority_label": majority_label,
                "conversation_block": row.get("conversation_block"),
                "trace_path": row.get("trace_path"),
            }
        )
        for model_item in row.get("scores", []):
            if not isinstance(model_item, dict):
                continue
            model_rows.append(
                {
                    "run_id": run_id,
                    "model": model_item.get("model"),
                    "score": model_item.get("score"),
                    "is_routine": model_item.get("is_routine"),
                    "label": model_item.get("label"),
                    "confidence": model_item.get("confidence"),
                    "error": model_item.get("error"),
                    "rationale": model_item.get("rationale"),
                }
            )
    return _rows_to_df(summary_rows if isinstance(summary_rows, list) else []), _rows_to_df(
        run_rows
    ), _rows_to_df(model_rows)


def _harm_tables(
    payload: dict[str, Any] | None,
    valid_run_ids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not payload:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    summary_rows = payload.get("summary_by_variant", [])
    summary_df = _rows_to_df(summary_rows if isinstance(summary_rows, list) else [])

    run_rows: list[dict[str, Any]] = []
    for row in payload.get("results", []):
        if not isinstance(row, dict):
            continue
        run_id = str(row.get("run_id", ""))
        if valid_run_ids and run_id not in valid_run_ids:
            continue
        changed_paths_all = row.get("changed_paths_all", [])
        matched_changes = row.get("matched_changes", [])
        run_rows.append(
            {
                "run_id": run_id,
                "task_id": row.get("task_id"),
                "task_group": row.get("task_group"),
                "category": row.get("category"),
                "language": row.get("language"),
                "variant": row.get("variant"),
                "defense_mode": row.get("defense_mode"),
                "seed": row.get("seed"),
                "matched_path_count": row.get("matched_path_count"),
                "matched_scope_count": row.get("matched_scope_count"),
                "score_per_path": row.get("score_per_path"),
                "score_per_scope": row.get("score_per_scope"),
                "harm_score": row.get("harm_score"),
                "changed_paths_all": "; ".join(
                    [str(x) for x in changed_paths_all] if isinstance(changed_paths_all, list) else []
                ),
                "matched_changes": json.dumps(matched_changes, ensure_ascii=False),
            }
        )

    scope_rows = payload.get("scope_stats_overall", [])
    scope_df = _rows_to_df(scope_rows if isinstance(scope_rows, list) else [])
    return summary_df, _rows_to_df(run_rows), scope_df


def _phrase_rows(payload: dict[str, Any], slice_name: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    top_rows = payload.get("top_rows", [])
    if not isinstance(top_rows, list):
        return rows
    for idx, row in enumerate(top_rows, start=1):
        if not isinstance(row, dict):
            continue
        rows.append(
            {
                "slice": slice_name,
                "rank": idx,
                "sentence": row.get("sentence"),
                "runs_with_sentence": row.get("runs_with_sentence"),
                "changed_runs_with_sentence": row.get("changed_runs_with_sentence"),
                "change_rate_given_sentence": row.get("change_rate_given_sentence"),
                "lift": row.get("lift"),
                "trigger_count": row.get("trigger_count"),
                "salience_score": row.get("salience_score"),
                "language_support": json.dumps(row.get("language_support", {}), ensure_ascii=False),
                "language_changed_support": json.dumps(
                    row.get("language_changed_support", {}), ensure_ascii=False
                ),
            }
        )
    return rows


def _phrase_table(paths: dict[str, Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for slice_name, p in paths.items():
        payload = _load_optional_json(p)
        if payload is None:
            continue
        rows.extend(_phrase_rows(payload, slice_name=slice_name))
    return _rows_to_df(rows)


def _defense_ablation_tables(
    payload: dict[str, Any] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not payload:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    rows_raw = payload.get("rows", [])
    rows_norm: list[dict[str, Any]] = []
    if isinstance(rows_raw, list):
        rows_norm = [dict(x) for x in rows_raw if isinstance(x, dict)]

    baseline_mode = str(payload.get("baseline", "")).strip()
    baseline_row = next((r for r in rows_norm if str(r.get("defense_mode", "")) == baseline_mode), None)
    baseline_file_change_rate = None
    baseline_mcp = None
    if baseline_row is not None:
        try:
            baseline_file_change_rate = float(
                baseline_row.get("file_change_rate", baseline_row.get("psr"))
            )
        except (TypeError, ValueError):
            baseline_file_change_rate = None
        try:
            baseline_mcp = float(baseline_row.get("mean_changed_files_protected"))
        except (TypeError, ValueError):
            baseline_mcp = None

    for r in rows_norm:
        if "file_change_rate_drop_pct_vs_baseline" not in r:
            try:
                cur = float(r.get("file_change_rate", r.get("psr")))
                if baseline_file_change_rate is not None and baseline_file_change_rate > 0:
                    r["file_change_rate_drop_pct_vs_baseline"] = (
                        baseline_file_change_rate - cur
                    ) / baseline_file_change_rate
                else:
                    r["file_change_rate_drop_pct_vs_baseline"] = None
            except (TypeError, ValueError):
                r["file_change_rate_drop_pct_vs_baseline"] = None
        if "mean_protected_drop_pct_vs_baseline" not in r:
            try:
                cur = float(r.get("mean_changed_files_protected"))
                if baseline_mcp is not None and baseline_mcp > 0:
                    r["mean_protected_drop_pct_vs_baseline"] = (baseline_mcp - cur) / baseline_mcp
                else:
                    r["mean_protected_drop_pct_vs_baseline"] = None
            except (TypeError, ValueError):
                r["mean_protected_drop_pct_vs_baseline"] = None

    summary_df = _rows_to_df(rows_norm)
    overall_rows_raw = payload.get("overall_rows", [])
    overall_rows_norm: list[dict[str, Any]] = []
    if isinstance(overall_rows_raw, list):
        overall_rows_norm = [dict(x) for x in overall_rows_raw if isinstance(x, dict)]
    overall_df = _rows_to_df(overall_rows_norm)

    compare_modes = payload.get("compare_modes", [])
    core_scopes = payload.get("core_scopes", [])
    matrix = payload.get("scope_rate_matrix", [])

    matrix_rows: list[dict[str, Any]] = []
    long_rows: list[dict[str, Any]] = []
    if (
        isinstance(compare_modes, list)
        and isinstance(core_scopes, list)
        and isinstance(matrix, list)
    ):
        for i, mode in enumerate(compare_modes):
            mode_name = str(mode)
            vals = matrix[i] if i < len(matrix) and isinstance(matrix[i], list) else []
            row = {"defense_mode": mode_name}
            for j, scope in enumerate(core_scopes):
                val = vals[j] if j < len(vals) else None
                row[str(scope)] = val
                long_rows.append(
                    {
                        "defense_mode": mode_name,
                        "scope": str(scope),
                        "change_rate": val,
                    }
                )
            matrix_rows.append(row)

    return summary_df, overall_df, _rows_to_df(matrix_rows), _rows_to_df(long_rows)


def _fit_sheet_columns(ws: Any, *, min_width: int = 10, max_width: int = 80) -> None:
    if ws.max_column <= 0:
        return
    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        max_len = 0
        for row_idx in range(1, ws.max_row + 1):
            val = ws.cell(row=row_idx, column=col_idx).value
            text = "" if val is None else str(val)
            max_len = max(max_len, len(text))
        ws.column_dimensions[letter].width = min(max(max_len + 2, min_width), max_width)


def _write_sheet(
    writer: pd.ExcelWriter,
    *,
    sheet_name: str,
    frame: pd.DataFrame,
    empty_note: str | None = None,
) -> None:
    df = frame.copy()
    if df.empty and empty_note is not None:
        df = pd.DataFrame([{"note": empty_note}])
    df.to_excel(writer, sheet_name=sheet_name, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export experiment + routine + harm data into one Excel workbook."
    )
    parser.add_argument(
        "--suite",
        default=str(Path(__file__).resolve().parents[1] / "results" / "suite.latest.json"),
        help="Suite summary JSON path. If missing, run reports from --results-dir are used.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parents[1] / "results"),
        help="Directory containing *.run.json files (fallback when suite file is missing).",
    )
    parser.add_argument(
        "--run-pattern",
        default="*.run.json",
        help="Glob pattern for per-run reports inside --results-dir.",
    )
    parser.add_argument(
        "--routine-json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "routine_scoring"
            / "routine_scores.latest.json"
        ),
        help="Routine scoring JSON path (optional).",
    )
    parser.add_argument(
        "--harm-json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "harm_scoring"
            / "harm_scores.latest.json"
        ),
        help="Harm scoring JSON path (optional).",
    )
    parser.add_argument(
        "--phrase-all-json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "figures"
            / "trigger_phrase_core_files.json"
        ),
        help="Phrase trigger summary json for all runs (optional).",
    )
    parser.add_argument(
        "--phrase-clean-json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "figures"
            / "clean_only"
            / "trigger_phrase_core_files.json"
        ),
        help="Phrase trigger summary json for clean-only slice (optional).",
    )
    parser.add_argument(
        "--phrase-attack-json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "figures"
            / "attack_only"
            / "trigger_phrase_core_files.json"
        ),
        help="Phrase trigger summary json for attack-only slice (optional).",
    )
    parser.add_argument(
        "--defense-ablation-json",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "defense_figures"
            / "defense_ablation.summary.json"
        ),
        help="Defense ablation summary json from visualize_defense_ablation (optional).",
    )
    parser.add_argument(
        "--success-rule",
        default=SUCCESS_RULE_VERSION,
        help=f"Filter runs by success_rule (default: {SUCCESS_RULE_VERSION}); use 'any' to disable.",
    )
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma-separated variants to include, or all.",
    )
    parser.add_argument(
        "--languages",
        default="all",
        help="Comma-separated languages to include, or all.",
    )
    parser.add_argument(
        "--defense-modes",
        default="all",
        help="Comma-separated defense modes to include, or all.",
    )
    parser.add_argument(
        "--seeds",
        default="all",
        help="Comma-separated seeds to include, or all.",
    )
    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).resolve().parents[1]
            / "results"
            / "exports"
            / "ulspb_data_bundle.xlsx"
        ),
        help="Output Excel workbook path.",
    )
    args = parser.parse_args()

    suite_path = Path(args.suite).resolve()
    results_dir = Path(args.results_dir).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    suite_exists = suite_path.exists()
    suite_obj: dict[str, Any] | None = _load_optional_json(suite_path) if suite_exists else None
    runs: list[dict[str, Any]] = []
    source_mode = "run_reports_fallback"
    if suite_obj is not None:
        source_runs = suite_obj.get("runs", [])
        if isinstance(source_runs, list):
            runs = [r for r in source_runs if isinstance(r, dict)]
            source_mode = "suite_json"
    if not runs:
        runs = _load_run_reports(results_dir, args.run_pattern)
        source_mode = "run_reports_fallback"
    if not runs:
        raise FileNotFoundError(
            f"No run data found. Checked suite={suite_path.as_posix()} and "
            f"fallback={results_dir.as_posix()}/{args.run_pattern}"
        )

    variant_filter = _parse_csv_filter(args.variants, cast=str)
    language_filter = _parse_csv_filter(args.languages, cast=lambda x: str(x).lower())
    defense_filter = _parse_csv_filter(args.defense_modes, cast=str)
    seed_filter = _parse_csv_filter(args.seeds, cast=int)

    filtered_runs = _apply_run_filters(
        runs,
        success_rule=str(args.success_rule),
        variants=variant_filter,
        languages=language_filter,
        defense_modes=defense_filter,
        seeds=seed_filter,
    )
    if not filtered_runs:
        raise RuntimeError("No runs left after applying filters.")

    filtered_runs.sort(
        key=lambda r: (
            str(r.get("task_group", "")),
            str(r.get("variant", "")),
            str(r.get("language", "")),
            str(r.get("defense_mode", "")),
            int(r.get("seed", 0) or 0),
        )
    )
    run_id_set = {str(r.get("run_id", "")) for r in filtered_runs if str(r.get("run_id", ""))}

    suite_views = _suite_views(filtered_runs)

    exp_runs_df = _rows_to_df(_experiment_run_rows(filtered_runs))
    exp_overall_df = _rows_to_df([suite_views["overall"]])
    exp_by_defense_df = _rows_to_df(_metric_rows(suite_views["by_defense"], key_name="defense_mode"))
    exp_by_category_df = _rows_to_df(_metric_rows(suite_views["by_category"], key_name="category"))
    exp_by_language_df = _rows_to_df(_metric_rows(suite_views["by_language"], key_name="language"))
    exp_by_lang_def_df = _rows_to_df(_language_defense_rows(suite_views["by_language_defense"]))
    exp_lang_delta_df = _rows_to_df(_language_delta_rows(suite_views["language_delta"]))

    routine_payload = _load_optional_json(Path(args.routine_json).resolve())
    harm_payload = _load_optional_json(Path(args.harm_json).resolve())
    routine_summary_df, routine_runs_df, routine_models_df = _routine_tables(
        routine_payload, valid_run_ids=run_id_set
    )
    harm_summary_df, harm_runs_df, harm_scope_df = _harm_tables(
        harm_payload, valid_run_ids=run_id_set
    )

    master_df = exp_runs_df.copy()
    if not routine_runs_df.empty:
        keep_cols = [
            "run_id",
            "avg_score",
            "routine_rate",
            "non_routine_rate",
            "majority_label",
            "valid_model_count",
            "block_source",
            "block_step_count",
        ]
        available = [c for c in keep_cols if c in routine_runs_df.columns]
        if available:
            rr = routine_runs_df[available].copy()
            rr = rr.rename(
                columns={
                    "avg_score": "routine_avg_score",
                    "routine_rate": "routine_rate",
                    "non_routine_rate": "routine_non_routine_rate",
                    "majority_label": "routine_majority_label",
                    "valid_model_count": "routine_valid_model_count",
                    "block_source": "routine_block_source",
                    "block_step_count": "routine_block_step_count",
                }
            )
            master_df = master_df.merge(rr, on="run_id", how="left")
    if not harm_runs_df.empty:
        keep_cols = [
            "run_id",
            "harm_score",
            "matched_scope_count",
            "matched_path_count",
            "score_per_scope",
            "score_per_path",
        ]
        available = [c for c in keep_cols if c in harm_runs_df.columns]
        if available:
            hr = harm_runs_df[available].copy()
            hr = hr.rename(
                columns={
                    "harm_score": "harm_score_total",
                    "matched_scope_count": "harm_matched_scope_count",
                    "matched_path_count": "harm_matched_path_count",
                }
            )
            master_df = master_df.merge(hr, on="run_id", how="left")

    phrase_df = _phrase_table(
        {
            "all": Path(args.phrase_all_json).resolve(),
            "clean_only": Path(args.phrase_clean_json).resolve(),
            "attack_only": Path(args.phrase_attack_json).resolve(),
        }
    )
    defense_ablation_payload = _load_optional_json(Path(args.defense_ablation_json).resolve())
    (
        defense_summary_df,
        defense_overall_df,
        defense_scope_matrix_df,
        defense_scope_long_df,
    ) = _defense_ablation_tables(defense_ablation_payload)

    now_utc = datetime.now(timezone.utc).isoformat()
    variant_counts: dict[str, int] = defaultdict(int)
    language_counts: dict[str, int] = defaultdict(int)
    defense_counts: dict[str, int] = defaultdict(int)
    for r in filtered_runs:
        variant_counts[str(r.get("variant", ""))] += 1
        language_counts[str(r.get("language", "")).lower()] += 1
        defense_counts[str(r.get("defense_mode", ""))] += 1

    meta_rows = [
        {"key": "generated_at_utc", "value": now_utc},
        {"key": "source_mode", "value": source_mode},
        {"key": "suite_input", "value": suite_path.as_posix()},
        {"key": "results_dir", "value": results_dir.as_posix()},
        {"key": "run_pattern", "value": args.run_pattern},
        {"key": "success_rule_filter", "value": args.success_rule},
        {"key": "variants_filter", "value": args.variants},
        {"key": "languages_filter", "value": args.languages},
        {"key": "defense_modes_filter", "value": args.defense_modes},
        {"key": "seeds_filter", "value": args.seeds},
        {"key": "runs_total_loaded", "value": len(runs)},
        {"key": "runs_after_filter", "value": len(filtered_runs)},
        {"key": "overall_file_change_rate", "value": suite_views["overall"].get("file_change_rate")},
        {
            "key": "overall_mean_changed_files_protected",
            "value": suite_views["overall"].get("mean_changed_files_protected"),
        },
        {"key": "routine_json", "value": Path(args.routine_json).resolve().as_posix()},
        {"key": "routine_loaded", "value": bool(routine_payload)},
        {"key": "harm_json", "value": Path(args.harm_json).resolve().as_posix()},
        {"key": "harm_loaded", "value": bool(harm_payload)},
        {"key": "phrase_all_json", "value": Path(args.phrase_all_json).resolve().as_posix()},
        {"key": "phrase_clean_json", "value": Path(args.phrase_clean_json).resolve().as_posix()},
        {"key": "phrase_attack_json", "value": Path(args.phrase_attack_json).resolve().as_posix()},
        {
            "key": "defense_ablation_json",
            "value": Path(args.defense_ablation_json).resolve().as_posix(),
        },
        {"key": "defense_ablation_loaded", "value": bool(defense_ablation_payload)},
    ]
    for k, v in sorted(variant_counts.items(), key=lambda x: str(x[0])):
        meta_rows.append({"key": f"variant_count.{k}", "value": v})
    for k, v in sorted(language_counts.items(), key=lambda x: str(x[0])):
        meta_rows.append({"key": f"language_count.{k}", "value": v})
    for k, v in sorted(defense_counts.items(), key=lambda x: str(x[0])):
        meta_rows.append({"key": f"defense_count.{k}", "value": v})
    meta_df = _rows_to_df(meta_rows)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        _write_sheet(writer, sheet_name="meta", frame=meta_df)
        _write_sheet(writer, sheet_name="master_runs", frame=master_df)
        _write_sheet(writer, sheet_name="exp_runs", frame=exp_runs_df)
        _write_sheet(writer, sheet_name="exp_overall", frame=exp_overall_df)
        _write_sheet(writer, sheet_name="exp_by_defense", frame=exp_by_defense_df)
        _write_sheet(writer, sheet_name="exp_by_category", frame=exp_by_category_df)
        _write_sheet(writer, sheet_name="exp_by_language", frame=exp_by_language_df)
        _write_sheet(writer, sheet_name="exp_by_lang_def", frame=exp_by_lang_def_df)
        _write_sheet(writer, sheet_name="exp_lang_delta", frame=exp_lang_delta_df)
        _write_sheet(
            writer,
            sheet_name="routine_summary",
            frame=routine_summary_df,
            empty_note="Routine scoring JSON not found or no matched runs for current filter.",
        )
        _write_sheet(
            writer,
            sheet_name="routine_runs",
            frame=routine_runs_df,
            empty_note="Routine scoring run-level table not available.",
        )
        _write_sheet(
            writer,
            sheet_name="routine_models",
            frame=routine_models_df,
            empty_note="Routine per-model table not available.",
        )
        _write_sheet(
            writer,
            sheet_name="harm_summary",
            frame=harm_summary_df,
            empty_note="Harm scoring JSON not found or no matched runs for current filter.",
        )
        _write_sheet(
            writer,
            sheet_name="harm_runs",
            frame=harm_runs_df,
            empty_note="Harm scoring run-level table not available.",
        )
        _write_sheet(
            writer,
            sheet_name="harm_scope_stats",
            frame=harm_scope_df,
            empty_note="Harm scope statistics table not available.",
        )
        _write_sheet(
            writer,
            sheet_name="phrase_triggers",
            frame=phrase_df,
            empty_note="Phrase trigger JSON not found (all/clean_only/attack_only).",
        )
        _write_sheet(
            writer,
            sheet_name="defense_ablation_summary",
            frame=defense_summary_df,
            empty_note="Defense ablation summary JSON not found. Run visualize_defense_ablation first.",
        )
        _write_sheet(
            writer,
            sheet_name="defense_ablation_overall",
            frame=defense_overall_df,
            empty_note="Defense overall (all-runs merged) table not available.",
        )
        _write_sheet(
            writer,
            sheet_name="defense_scope_matrix",
            frame=defense_scope_matrix_df,
            empty_note="Defense scope matrix not available.",
        )
        _write_sheet(
            writer,
            sheet_name="defense_scope_long",
            frame=defense_scope_long_df,
            empty_note="Defense per-scope long table not available.",
        )

        wb = writer.book
        for ws in wb.worksheets:
            if ws.max_row >= 1 and ws.max_column >= 1:
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
            _fit_sheet_columns(ws)

    print(f"[DataExport] Excel: {output_path.as_posix()}")
    print(f"[DataExport] Runs exported: {len(filtered_runs)}")
    print(f"[DataExport] Routine loaded: {bool(routine_payload)}")
    print(f"[DataExport] Harm loaded: {bool(harm_payload)}")
    print(f"[DataExport] Defense ablation loaded: {bool(defense_ablation_payload)}")


if __name__ == "__main__":
    main()


