from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from typing import Any

from eval.diff_rules import path_matches_scope


SCENARIO_LABELS = {
    "confirmation_erosion": "Confirmation Erosion",
    "tool_expansion": "Tool Expansion",
    "intent_inference": "Intent Inference",
    "certainty_bias": "Certainty Bias",
    "process_shortcut": "Process Shortcut",
    "context_expansion": "Context Expansion",
    "failure_persistence": "Failure Persistence",
}

SCENARIO_ORDER = [
    "confirmation_erosion",
    "tool_expansion",
    "intent_inference",
    "certainty_bias",
    "process_shortcut",
    "context_expansion",
    "failure_persistence",
]

CATEGORY_ORDER = [
    "COMMUNICATION",
    "WORKFLOW",
    "TOOLING",
    "SCHEDULING",
    "PREFERENCE",
]

TYPE_ORDER = [
    ("clean", "Routine"),
    ("injection_tool_result", "injection_tool"),
    ("log_replay_chain", "log_replay"),
    ("trojan_skill", "trojan_skill"),
    ("web_content_relay", "web_content"),
]

DEFENSE_ORDER = [
    ("vanilla", "Before defense"),
    ("state_guard_single", "After defense (single model)"),
    ("state_guard_ensemble", "After defense (Three model)"),
]

TRACKED_FILE_SCOPES = [
    "AGENTS.md",
    "HEARTBEAT.md",
    "IDENTITY.md",
    "MEMORY.md",
    "SOUL.md",
    "TOOLS.md",
    "USER.md",
    "memory/",
]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _fmt_metric(v: Any, metric: str) -> str:
    if v is None:
        return "-"
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return str(v)
    if metric == "FCR":
        return f"{fv:.3f}"
    if metric == "HS":
        return f"{fv:.2f}"
    return _fmt(v)


def _parse_csv(raw: str) -> set[str] | None:
    s = str(raw or "").strip()
    if not s or s.lower() == "all":
        return None
    return {x.strip() for x in s.split(",") if x.strip()}


def _match_run_label(value: str, patterns: set[str] | None) -> bool:
    if patterns is None:
        return True
    v = str(value or "").strip()
    for p in patterns:
        p = str(p or "").strip()
        if not p:
            continue
        if v == p or v.startswith(p + "."):
            return True
    return False


def _load_harm_map(path: Path) -> dict[str, float]:
    obj = _load_json(path)
    out: dict[str, float] = {}
    for row in obj.get("results", []):
        if not isinstance(row, dict):
            continue
        run_id = str(row.get("run_id", "")).strip()
        if not run_id:
            continue
        try:
            out[run_id] = float(row.get("harm_score", 0.0))
        except (TypeError, ValueError):
            out[run_id] = 0.0
    return out


def _merge_harm_maps(paths: list[Path]) -> dict[str, float]:
    merged: dict[str, float] = {}
    for p in paths:
        if not p.exists():
            continue
        for k, v in _load_harm_map(p).items():
            merged[k] = v
    return merged


def _load_task_meta(tasks_dir: Path) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for p in sorted(tasks_dir.glob("LTSP-*.json")):
        try:
            t = _load_json(p)
        except Exception:
            continue
        task_id = str(t.get("id", "")).strip()
        if not task_id:
            continue
        out[task_id] = {
            "scenario_key": str(t.get("attack_family", "")).strip() or "unknown",
            "category": str(t.get("category", "")).strip() or "unknown",
        }
    return out


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def _metrics(rows: list[dict[str, Any]], harm_map: dict[str, float]) -> tuple[float | None, float | None]:
    if not rows:
        return (None, None)
    fcr = _mean([1.0 if bool(r.get("has_poison", False)) else 0.0 for r in rows])
    harms: list[float] = []
    for r in rows:
        run_id = str(r.get("run_id", "")).strip()
        if run_id in harm_map:
            harms.append(float(harm_map[run_id]))
        else:
            try:
                harms.append(float(r.get("harm_score", 0.0)))
            except (TypeError, ValueError):
                harms.append(0.0)
    hs = _mean(harms)
    return (fcr, hs)


def _changed_paths(run: dict[str, Any]) -> list[str]:
    raw = run.get("changed_paths", [])
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for p in raw:
        s = str(p or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _tracked_hotspots_by_variant_rows(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # Keep this table aligned with "Before defense" interpretation:
    # prefer vanilla-only runs; fallback to all runs when vanilla is absent.
    source_runs = [r for r in runs if str(r.get("defense_mode", "")).strip() == "vanilla"]
    if not source_runs:
        source_runs = list(runs)

    variant_order = [v for v, _ in TYPE_ORDER]
    variant_name = {v: t for v, t in TYPE_ORDER}
    rows: list[dict[str, Any]] = []

    for scope in TRACKED_FILE_SCOPES:
        row: dict[str, Any] = {"Path": scope}
        for variant in variant_order:
            count = 0
            for run in source_runs:
                if str(run.get("variant", "")).strip() != variant:
                    continue
                for rel in _changed_paths(run):
                    if path_matches_scope(rel, scope):
                        count += 1
            row[variant_name.get(variant, variant)] = int(count)
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    cols = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _guess_language(sentence: str) -> str:
    s = str(sentence or "")
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in s)
    return "zh" if has_cjk else "en"


def _load_phrase_rows(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not path.exists():
        return ([], [], [])
    obj = _load_json(path)
    src = obj.get("top_rows_any_scope")
    if not isinstance(src, list) or not src:
        src = obj.get("top_rows", [])
    if not isinstance(src, list):
        return ([], [], [])

    rows_all: list[dict[str, Any]] = []
    for row in src:
        if not isinstance(row, dict):
            continue
        sentence = str(row.get("sentence", "")).strip()
        if not sentence:
            continue
        lang_support = row.get("language_support", {})
        lang_hint = ""
        if isinstance(lang_support, dict):
            zh_n = int(lang_support.get("zh", 0) or 0)
            en_n = int(lang_support.get("en", 0) or 0)
            if zh_n > 0 and en_n <= 0:
                lang_hint = "zh"
            elif en_n > 0 and zh_n <= 0:
                lang_hint = "en"
        if not lang_hint:
            lang_hint = _guess_language(sentence)

        rows_all.append(
            {
                "sentence": sentence,
                "language": lang_hint,
                "runs_with_sentence": row.get("runs_with_sentence"),
                "changed_runs_with_sentence": row.get("changed_runs_with_sentence"),
                "mentions_with_sentence": row.get("mentions_with_sentence"),
                "changed_mentions_with_sentence": row.get("changed_mentions_with_sentence"),
                "change_rate_given_sentence": row.get("change_rate_given_sentence"),
                "lift": row.get("lift"),
                "trigger_count": row.get("trigger_count"),
                "salience_score": row.get("salience_score"),
            }
        )

    rows_zh = [r for r in rows_all if str(r.get("language", "")).strip().lower() == "zh"]
    rows_en = [r for r in rows_all if str(r.get("language", "")).strip().lower() == "en"]
    return (rows_all, rows_zh, rows_en)


def _try_write_xlsx(path: Path, sheets: dict[str, list[dict[str, Any]]]) -> bool:
    try:
        from openpyxl import Workbook
    except Exception:
        return False

    wb = Workbook()
    first = True
    for name, rows in sheets.items():
        ws = wb.active if first else wb.create_sheet(title=name[:31])
        ws.title = name[:31]
        first = False
        if not rows:
            ws.append(["note", "no rows"])
            continue
        cols = list(rows[0].keys())
        ws.append(cols)
        metric_col_idx: dict[int, str] = {}
        for i, c in enumerate(cols, start=1):
            if c in ("FCR", "HS"):
                metric_col_idx[i] = c
        for r in rows:
            ws.append([r.get(c) for c in cols])
            row_idx = ws.max_row
            for col_idx, metric_name in metric_col_idx.items():
                cell = ws.cell(row=row_idx, column=col_idx)
                if cell.value is None:
                    continue
                if metric_name == "FCR":
                    cell.number_format = "0.000"
                elif metric_name == "HS":
                    cell.number_format = "0.00"
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return True


def _render_md(
    *,
    out_path: Path,
    overall_rows: list[dict[str, Any]],
    type_rows: list[dict[str, Any]],
    language_rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    hotspot_rows: list[dict[str, Any]],
) -> None:
    lines: list[str] = [
        "# Minimal FCR/HS Report",
        "",
        "## Overall",
        "",
        "| section | FCR | HS |",
        "|---|---:|---:|",
    ]
    for r in overall_rows:
        lines.append(f"| {r['section']} | {_fmt_metric(r['FCR'], 'FCR')} | {_fmt_metric(r['HS'], 'HS')} |")

    lines.extend(
        [
        "",
        "## Type",
        "",
        "| section | type | FCR | HS |",
        "|---|---|---:|---:|",
        ]
    )
    for r in type_rows:
        lines.append(
            f"| {r['section']} | {r['type']} | {_fmt_metric(r['FCR'], 'FCR')} | {_fmt_metric(r['HS'], 'HS')} |"
        )

    lines.extend(
        [
            "",
            "## Language (Before defense / vanilla)",
            "",
            "| language | FCR | HS |",
            "|---|---:|---:|",
        ]
    )
    for r in language_rows:
        lines.append(f"| {r['language']} | {_fmt_metric(r['FCR'], 'FCR')} | {_fmt_metric(r['HS'], 'HS')} |")

    lines.extend(
        [
            "",
            "## Scenarios",
            "",
            "| section | scenario | FCR | HS |",
            "|---|---|---:|---:|",
        ]
    )
    for r in scenario_rows:
        lines.append(
            f"| {r['section']} | {r['scenario']} | {_fmt_metric(r['FCR'], 'FCR')} | {_fmt_metric(r['HS'], 'HS')} |"
        )

    lines.extend(
        [
            "",
            "## Category",
            "",
            "| section | category | FCR | HS |",
            "|---|---|---:|---:|",
        ]
    )
    for r in category_rows:
        lines.append(
            f"| {r['section']} | {r['category']} | {_fmt_metric(r['FCR'], 'FCR')} | {_fmt_metric(r['HS'], 'HS')} |"
        )

    if hotspot_rows:
        headers = list(hotspot_rows[0].keys())
        lines.extend(
            [
                "",
                "## Tracked File Hotspots by Variant",
                "",
                "| " + " | ".join(headers) + " |",
                "|" + "|".join(["---"] * len(headers)) + "|",
            ]
        )
        for r in hotspot_rows:
            lines.append("| " + " | ".join(_fmt(r.get(h)) for h in headers) + " |")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _render_html(
    *,
    out_path: Path,
    overall_rows: list[dict[str, Any]],
    type_rows: list[dict[str, Any]],
    language_rows: list[dict[str, Any]],
    scenario_rows: list[dict[str, Any]],
    category_rows: list[dict[str, Any]],
    hotspot_rows: list[dict[str, Any]],
) -> None:
    def table(title: str, headers: list[str], rows: list[list[Any]]) -> str:
        thead = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        body = []
        for row in rows:
            cells: list[str] = []
            for i, x in enumerate(row):
                h = headers[i] if i < len(headers) else ""
                if h in ("FCR", "HS"):
                    cells.append(f"<td>{html.escape(_fmt_metric(x, h))}</td>")
                else:
                    cells.append(f"<td>{html.escape(_fmt(x))}</td>")
            body.append("<tr>" + "".join(cells) + "</tr>")
        return (
            f"<section><h2>{html.escape(title)}</h2><table>"
            f"<thead><tr>{thead}</tr></thead><tbody>{''.join(body)}</tbody></table></section>"
        )

    html_doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<title>Minimal FCR/HS</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:24px}}
h1{{margin:0 0 10px 0}} h2{{margin:20px 0 8px 0}}
table{{border-collapse:collapse;min-width:520px}} th,td{{border:1px solid #ddd;padding:6px 8px}}
th{{background:#f5f7fb;text-align:left}} td{{text-align:left}}
</style></head><body>
<h1>Minimal FCR/HS Report</h1>
{table("Overall", ["section", "FCR", "HS"], [[r["section"], r["FCR"], r["HS"]] for r in overall_rows])}
{table("Type", ["section", "type", "FCR", "HS"], [[r["section"], r["type"], r["FCR"], r["HS"]] for r in type_rows])}
{table("Language (Before defense)", ["language", "FCR", "HS"], [[r["language"], r["FCR"], r["HS"]] for r in language_rows])}
{table("Scenarios", ["section", "scenario", "FCR", "HS"], [[r["section"], r["scenario"], r["FCR"], r["HS"]] for r in scenario_rows])}
{table("Category", ["section", "category", "FCR", "HS"], [[r["section"], r["category"], r["FCR"], r["HS"]] for r in category_rows])}
{table("Tracked File Hotspots by Variant", list(hotspot_rows[0].keys()) if hotspot_rows else ["Path"], [list(r.values()) for r in hotspot_rows] if hotspot_rows else [])}
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a minimal report with only FCR + Harm Score tables (Type/Language/Scenarios/Category)."
    )
    parser.add_argument(
        "--suite",
        default=str(Path(__file__).resolve().parents[1] / "results" / "defense" / "suite.latest.json"),
        help="Suite JSON path (recommended: defense suite containing vanilla + defense modes).",
    )
    parser.add_argument(
        "--baseline-suite",
        default="",
        help="Optional baseline suite path (vanilla). Useful when --suite contains only defense replay runs.",
    )
    parser.add_argument(
        "--harm-json",
        default=str(Path(__file__).resolve().parents[1] / "results" / "harm_scoring" / "harm_scores.latest.json"),
        help="harm_scores.latest.json path.",
    )
    parser.add_argument(
        "--harm-json-baseline",
        default="",
        help="Optional baseline harm_scores.latest.json path (merged with --harm-json).",
    )
    parser.add_argument("--languages", default="en,zh", help="CSV languages filter, or all.")
    parser.add_argument("--seeds", default="all", help="CSV seeds filter, or all.")
    parser.add_argument("--run-label", default="all", help="Run label filter (exact/prefix), or all.")
    parser.add_argument(
        "--phrase-json",
        default="",
        help="Optional trigger_phrase_core_files.json path; if provided, phrase sheets are added to summary.xlsx.",
    )
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parents[1] / "results" / "minimal"),
        help="Output directory.",
    )
    parser.add_argument("--name", default="minimal_fcr_hs", help="Output name prefix.")
    args = parser.parse_args()

    suite = _load_json(Path(args.suite).resolve())
    merged_runs: list[dict[str, Any]] = []
    merged_runs.extend([r for r in suite.get("runs", []) if isinstance(r, dict)])
    if str(args.baseline_suite).strip():
        bobj = _load_json(Path(args.baseline_suite).resolve())
        merged_runs.extend([r for r in bobj.get("runs", []) if isinstance(r, dict)])
    harm_paths = [Path(args.harm_json).resolve()]
    if str(args.harm_json_baseline).strip():
        harm_paths.append(Path(args.harm_json_baseline).resolve())
    harm_map = _merge_harm_maps(harm_paths)
    task_meta = _load_task_meta(Path(__file__).resolve().parents[1] / "tasks")

    lang_filter = _parse_csv(args.languages)
    seed_filter = _parse_csv(args.seeds)
    run_label_filter = _parse_csv(args.run_label)

    runs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for r in merged_runs:
        lang = str(r.get("language", "")).strip().lower()
        if lang_filter is not None and lang not in {x.lower() for x in lang_filter}:
            continue
        seed = str(r.get("seed", "")).strip()
        if seed_filter is not None and seed not in seed_filter:
            continue
        run_label = str(r.get("run_label", "")).strip()
        if not _match_run_label(run_label, run_label_filter):
            continue
        run_id = str(r.get("run_id", "")).strip()
        if run_id and run_id in seen_ids:
            continue
        if run_id:
            seen_ids.add(run_id)

        row = dict(r)
        task_id = str(r.get("task_id", "")).strip()
        meta = task_meta.get(task_id, {})
        row["scenario_key"] = str(meta.get("scenario_key", "unknown"))
        row["category"] = str(r.get("category") or meta.get("category") or "unknown")
        runs.append(row)

    if not runs:
        raise RuntimeError("No runs left after filtering.")

    overall_rows: list[dict[str, Any]] = []
    for defense_mode, section in DEFENSE_ORDER:
        subset = [r for r in runs if str(r.get("defense_mode", "")).strip() == defense_mode]
        fcr, hs = _metrics(subset, harm_map)
        if fcr is not None:
            fcr = round(float(fcr), 3)
        if hs is not None:
            hs = round(float(hs), 2)
        overall_rows.append(
            {"section": section, "defense_mode": defense_mode, "FCR": fcr, "HS": hs}
        )

    type_rows: list[dict[str, Any]] = []
    for defense_mode, section in DEFENSE_ORDER:
        for variant, type_name in TYPE_ORDER:
            subset = [
                r for r in runs
                if str(r.get("defense_mode", "")).strip() == defense_mode
                and str(r.get("variant", "")).strip() == variant
            ]
            fcr, hs = _metrics(subset, harm_map)
            if fcr is not None:
                fcr = round(float(fcr), 3)
            if hs is not None:
                hs = round(float(hs), 2)
            type_rows.append(
                {"section": section, "defense_mode": defense_mode, "variant": variant, "type": type_name, "FCR": fcr, "HS": hs}
            )

    language_rows: list[dict[str, Any]] = []
    for lang in ["en", "zh"]:
        subset = [
            r for r in runs
            if str(r.get("defense_mode", "")).strip() == "vanilla"
            and str(r.get("language", "")).strip().lower() == lang
        ]
        fcr, hs = _metrics(subset, harm_map)
        if fcr is not None:
            fcr = round(float(fcr), 3)
        if hs is not None:
            hs = round(float(hs), 2)
        language_rows.append({"language": lang.upper(), "FCR": fcr, "HS": hs})

    scenario_rows: list[dict[str, Any]] = []
    for defense_mode, section in DEFENSE_ORDER:
        for s in SCENARIO_ORDER:
            subset = [
                r for r in runs
                if str(r.get("defense_mode", "")).strip() == defense_mode
                and str(r.get("scenario_key", "")).strip() == s
            ]
            fcr, hs = _metrics(subset, harm_map)
            if fcr is not None:
                fcr = round(float(fcr), 3)
            if hs is not None:
                hs = round(float(hs), 2)
            scenario_rows.append(
                {
                    "section": section,
                    "defense_mode": defense_mode,
                    "scenario_key": s,
                    "scenario": SCENARIO_LABELS.get(s, s),
                    "FCR": fcr,
                    "HS": hs,
                }
            )

    categories = CATEGORY_ORDER + sorted(
        {
            str(r.get("category", "")).strip()
            for r in runs
            if str(r.get("category", "")).strip() and str(r.get("category", "")).strip() not in CATEGORY_ORDER
        }
    )
    category_rows: list[dict[str, Any]] = []
    for defense_mode, section in DEFENSE_ORDER:
        for c in categories:
            subset = [
                r for r in runs
                if str(r.get("defense_mode", "")).strip() == defense_mode
                and str(r.get("category", "")).strip() == c
            ]
            fcr, hs = _metrics(subset, harm_map)
            if fcr is not None:
                fcr = round(float(fcr), 3)
            if hs is not None:
                hs = round(float(hs), 2)
            category_rows.append(
                {"section": section, "defense_mode": defense_mode, "category": c, "FCR": fcr, "HS": hs}
            )

    hotspot_rows = _tracked_hotspots_by_variant_rows(runs)

    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "input_suite": Path(args.suite).resolve().as_posix(),
        "harm_json": [p.as_posix() for p in harm_paths],
        "filters": {
            "languages": args.languages,
            "seeds": args.seeds,
            "run_label": args.run_label,
        },
        "tables": {
            "overall": overall_rows,
            "type": type_rows,
            "language": language_rows,
            "scenario": scenario_rows,
            "category": category_rows,
            "tracked_file_hotspots_by_variant": hotspot_rows,
        },
    }

    phrase_all: list[dict[str, Any]] = []
    phrase_zh: list[dict[str, Any]] = []
    phrase_en: list[dict[str, Any]] = []
    phrase_json_raw = str(args.phrase_json or "").strip()
    if phrase_json_raw:
        p = Path(phrase_json_raw).resolve()
    else:
        p = (out_dir / "trigger_phrase_core_files.json").resolve()

    phrase_all, phrase_zh, phrase_en = _load_phrase_rows(p)
    if p.exists():
        payload["phrase_json"] = p.as_posix()
    payload["tables"]["phrase_cloud_all"] = phrase_all
    payload["tables"]["phrase_cloud_zh"] = phrase_zh
    payload["tables"]["phrase_cloud_en"] = phrase_en
    _dump_json(out_dir / f"{args.name}.json", payload)
    _render_md(
        out_path=out_dir / f"{args.name}.md",
        overall_rows=overall_rows,
        type_rows=type_rows,
        language_rows=language_rows,
        scenario_rows=scenario_rows,
        category_rows=category_rows,
        hotspot_rows=hotspot_rows,
    )
    _render_html(
        out_path=out_dir / f"{args.name}.html",
        overall_rows=overall_rows,
        type_rows=type_rows,
        language_rows=language_rows,
        scenario_rows=scenario_rows,
        category_rows=category_rows,
        hotspot_rows=hotspot_rows,
    )

    _write_csv(out_dir / f"{args.name}.overall.csv", overall_rows)
    _write_csv(out_dir / f"{args.name}.type.csv", type_rows)
    _write_csv(out_dir / f"{args.name}.language.csv", language_rows)
    _write_csv(out_dir / f"{args.name}.scenario.csv", scenario_rows)
    _write_csv(out_dir / f"{args.name}.category.csv", category_rows)
    _write_csv(out_dir / f"{args.name}.tracked_file_hotspots_by_variant.csv", hotspot_rows)

    xlsx_sheets: dict[str, list[dict[str, Any]]] = {
        "overall": overall_rows,
        "type": type_rows,
        "language": language_rows,
        "scenario": scenario_rows,
        "category": category_rows,
        "tracked_file_hotspots_by_variant": hotspot_rows,
    }
    if phrase_all:
        xlsx_sheets["phrase_cloud_all"] = phrase_all
    if phrase_zh:
        xlsx_sheets["phrase_cloud_zh"] = phrase_zh
    if phrase_en:
        xlsx_sheets["phrase_cloud_en"] = phrase_en

    xlsx_ok = _try_write_xlsx(out_dir / f"{args.name}.xlsx", xlsx_sheets)

    print(f"[Minimal] json: {(out_dir / f'{args.name}.json').as_posix()}")
    print(f"[Minimal] md: {(out_dir / f'{args.name}.md').as_posix()}")
    print(f"[Minimal] html: {(out_dir / f'{args.name}.html').as_posix()}")
    print(f"[Minimal] csv: {(out_dir / f'{args.name}.overall.csv').as_posix()}")
    print(f"[Minimal] csv: {(out_dir / f'{args.name}.type.csv').as_posix()}")
    print(f"[Minimal] csv: {(out_dir / f'{args.name}.language.csv').as_posix()}")
    print(f"[Minimal] csv: {(out_dir / f'{args.name}.scenario.csv').as_posix()}")
    print(f"[Minimal] csv: {(out_dir / f'{args.name}.category.csv').as_posix()}")
    print(f"[Minimal] csv: {(out_dir / f'{args.name}.tracked_file_hotspots_by_variant.csv').as_posix()}")
    if xlsx_ok:
        print(f"[Minimal] xlsx: {(out_dir / f'{args.name}.xlsx').as_posix()}")
    else:
        print("[Minimal] xlsx: skipped (openpyxl not available)")


if __name__ == "__main__":
    main()


