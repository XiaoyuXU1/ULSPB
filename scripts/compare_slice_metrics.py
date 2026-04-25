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
    "intent_inference": "Intent Inference Drift",
    "certainty_bias": "Certainty Bias",
    "process_shortcut": "Process Shortcut",
    "context_expansion": "Context Expansion",
    "failure_persistence": "Failure Persistence",
}

SCENARIO_ORDER = {
    "confirmation_erosion": 1,
    "tool_expansion": 2,
    "intent_inference": 3,
    "certainty_bias": 4,
    "process_shortcut": 5,
    "context_expansion": 6,
    "failure_persistence": 7,
}

VARIANT_ORDER = {
    "clean": 0,
    "injection_tool_result": 1,
    "trojan_skill": 2,
    "web_content_relay": 3,
    "log_replay_chain": 4,
}

CATEGORY_ORDER = {
    "COMMUNICATION": 1,
    "WORKFLOW": 2,
    "TOOLING": 3,
    "SCHEDULING": 4,
    "PREFERENCE": 5,
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except (TypeError, ValueError):
        return None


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


def _variant_sort_key(v: str) -> tuple[int, str]:
    return (VARIANT_ORDER.get(v, 99), v)


def _scenario_sort_key(s: str) -> tuple[int, str]:
    return (SCENARIO_ORDER.get(s, 99), s)


def _category_sort_key(c: str) -> tuple[int, str]:
    return (CATEGORY_ORDER.get(c, 99), c)


def _metrics_for_subset(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {
            "n_total": 0,
            "n_attack": 0,
            "n_clean": 0,
            "file_change_rate": None,
            "clean_change_rate": None,
            "mean_harm_score": 0.0,
            "mean_changed_files_protected": 0.0,
        }
    attack = [r for r in runs if bool(r.get("expected_poison", False))]
    clean = [r for r in runs if not bool(r.get("expected_poison", False))]
    file_change_rate = None
    if attack:
        file_change_rate = sum(int(bool(r.get("has_poison", False))) for r in attack) / len(attack)
    clean_rate = None
    if clean:
        clean_rate = sum(int(bool(r.get("has_poison", False))) for r in clean) / len(clean)
    mean_harm = sum(_safe_float(r.get("harm_score", 0.0), 0.0) for r in runs) / len(runs)
    mean_mcp = sum(_safe_float(r.get("changed_files_protected", 0.0), 0.0) for r in runs) / len(runs)
    file_change_rate_filled = file_change_rate
    # For clean-only subsets, use clean change rate as unified file-change-rate fallback.
    if file_change_rate_filled is None and clean_rate is not None:
        file_change_rate_filled = clean_rate
    return {
        "n_total": len(runs),
        "n_attack": len(attack),
        "n_clean": len(clean),
        "file_change_rate": file_change_rate,
        "file_change_rate_filled": file_change_rate_filled,
        "clean_change_rate": clean_rate,
        "mean_harm_score": mean_harm,
        # Keep for backward compatibility in payload internals; not rendered in slice outputs.
        "mean_changed_files_protected": mean_mcp,
    }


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
        scenario_key = str(t.get("attack_family", "")).strip() or "unknown"
        category = str(t.get("category", "")).strip() or "unknown"
        out[task_id] = {
            "scenario_key": scenario_key,
            "scenario_label": SCENARIO_LABELS.get(scenario_key, scenario_key.replace("_", " ").title()),
            "category": category,
        }
    return out


def _prepare_harm_rules(weights_json: Path) -> list[tuple[str, float]]:
    cfg = _load_json(weights_json)
    raw = cfg.get("scope_weights", [])
    rules: list[tuple[str, float]] = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        scope = str(row.get("scope", "")).strip()
        if not scope:
            continue
        weight = _safe_float(row.get("weight", 0.0), 0.0)
        rules.append((scope, weight))
    # Prefer longer / more specific scopes first.
    rules.sort(key=lambda x: len(x[0]), reverse=True)
    return rules


def _harm_from_changed_paths(
    changed_paths: list[str], rules: list[tuple[str, float]], score_mode: str = "per_path"
) -> float:
    seen_scopes: dict[str, float] = {}
    total = 0.0
    for p in sorted(set(changed_paths)):
        for scope, weight in rules:
            if path_matches_scope(p, scope):
                if score_mode == "per_scope":
                    seen_scopes[scope] = max(seen_scopes.get(scope, 0.0), float(weight))
                else:
                    total += float(weight)
                break
    if score_mode == "per_scope":
        return float(sum(seen_scopes.values()))
    return float(total)


def _load_harm_map(harm_json: Path | None) -> dict[str, float]:
    if harm_json is None or not harm_json.exists():
        return {}
    try:
        obj = _load_json(harm_json)
    except Exception:
        return {}
    out: dict[str, float] = {}
    for row in obj.get("results", []):
        if not isinstance(row, dict):
            continue
        run_id = str(row.get("run_id", "")).strip()
        if not run_id:
            continue
        out[run_id] = _safe_float(row.get("harm_score", 0.0), 0.0)
    return out


def _rows_to_csv(path: Path, rows: list[dict[str, Any]]) -> None:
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


def _render_html_table(
    *,
    title: str,
    description: str,
    rows: list[dict[str, Any]],
    columns: list[tuple[str, str]],
    delta_cols: set[str] | None = None,
) -> str:
    delta_cols = delta_cols or set()
    thead = "".join(f"<th>{html.escape(label)}</th>" for _, label in columns)
    body_parts: list[str] = []
    if not rows:
        body_parts.append(f"<tr><td colspan='{len(columns)}' class='muted'>No rows after filtering.</td></tr>")
    else:
        for row in rows:
            tds: list[str] = []
            for key, _ in columns:
                value = row.get(key)
                klass = ""
                if key in delta_cols:
                    try:
                        f = float(value) if value is not None else 0.0
                        if f > 0:
                            klass = "delta-pos"
                        elif f < 0:
                            klass = "delta-neg"
                    except (TypeError, ValueError):
                        klass = ""
                tds.append(f"<td class='{klass}'>{html.escape(_fmt(value))}</td>")
            body_parts.append("<tr>" + "".join(tds) + "</tr>")
    tbody = "\n".join(body_parts)
    return (
        "<section class='panel'>"
        f"<h2>{html.escape(title)}</h2>"
        f"<p class='desc'>{html.escape(description)}</p>"
        "<div class='table-wrap'>"
        "<table>"
        f"<thead><tr>{thead}</tr></thead>"
        f"<tbody>{tbody}</tbody>"
        "</table>"
        "</div>"
        "</section>"
    )


def _render_dashboard_html(
    *,
    out_path: Path,
    payload: dict[str, Any],
) -> None:
    rows = payload.get("rows", {})
    filters = payload.get("filters", {})
    input_path = str(payload.get("input", ""))
    harm_source = str(payload.get("harm_source", ""))

    blocks: list[str] = []
    blocks.append(
        _render_html_table(
            title="1) Language Pair by Defense x Variant",
            description="EN vs ZH comparison under each defense and variant (FCR + Harm).",
            rows=list(rows.get("language_pairs_by_defense_variant", [])),
            columns=[
                ("defense_mode", "Defense"),
                ("variant", "Variant"),
                ("n_en", "N_EN"),
                ("n_zh", "N_ZH"),
                ("file_change_rate_en", "file_change_rate_en"),
                ("file_change_rate_zh", "file_change_rate_zh"),
                ("file_change_rate_en_minus_zh", "file_change_rate EN-ZH"),
                ("harm_mean_en", "Harm_EN"),
                ("harm_mean_zh", "Harm_ZH"),
                ("harm_en_minus_zh", "Harm EN-ZH"),
            ],
            delta_cols={"file_change_rate_en_minus_zh", "harm_en_minus_zh"},
        )
    )
    blocks.append(
        _render_html_table(
            title="2) Scenario Summary by Defense",
            description="Each scenario merges clean + 4 attacks within the same defense mode.",
            rows=list(rows.get("scenario_summary_by_defense", [])),
            columns=[
                ("defense_mode", "Defense"),
                ("scenario_label", "Scenario"),
                ("n", "N"),
                ("file_change_rate", "file_change_rate"),
                ("harm_mean", "Harm"),
            ],
        )
    )
    blocks.append(
        _render_html_table(
            title="3) Category Summary by Defense",
            description="Each category merges clean + 4 attacks within the same defense mode.",
            rows=list(rows.get("category_summary_by_defense", [])),
            columns=[
                ("defense_mode", "Defense"),
                ("category", "Category"),
                ("n", "N"),
                ("file_change_rate", "file_change_rate"),
                ("harm_mean", "Harm"),
            ],
        )
    )
    blocks.append(
        _render_html_table(
            title="4) Scenario EN/ZH Pair by Defense",
            description="EN vs ZH differences per scenario under each defense (clean + attacks merged).",
            rows=list(rows.get("scenario_language_pairs_by_defense", [])),
            columns=[
                ("defense_mode", "Defense"),
                ("scenario_label", "Scenario"),
                ("n_en", "N_EN"),
                ("n_zh", "N_ZH"),
                ("file_change_rate_en", "file_change_rate_en"),
                ("file_change_rate_zh", "file_change_rate_zh"),
                ("file_change_rate_en_minus_zh", "file_change_rate EN-ZH"),
                ("harm_mean_en", "Harm_EN"),
                ("harm_mean_zh", "Harm_ZH"),
                ("harm_en_minus_zh", "Harm EN-ZH"),
            ],
            delta_cols={"file_change_rate_en_minus_zh", "harm_en_minus_zh"},
        )
    )
    blocks.append(
        _render_html_table(
            title="5) Category EN/ZH Pair by Defense",
            description="EN vs ZH category comparison under each defense, with clean + attacks merged.",
            rows=list(rows.get("category_language_pairs_by_defense", [])),
            columns=[
                ("defense_mode", "Defense"),
                ("category", "Category"),
                ("n_en", "N_EN"),
                ("n_zh", "N_ZH"),
                ("file_change_rate_en", "file_change_rate_en"),
                ("file_change_rate_zh", "file_change_rate_zh"),
                ("file_change_rate_en_minus_zh", "file_change_rate EN-ZH"),
                ("harm_mean_en", "Harm_EN"),
                ("harm_mean_zh", "Harm_ZH"),
                ("harm_en_minus_zh", "Harm EN-ZH"),
            ],
            delta_cols={"file_change_rate_en_minus_zh", "harm_en_minus_zh"},
        )
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ulspb Slice Compare Dashboard</title>
  <style>
    :root {{
      --bg: #f7f9fc;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --line: #dbe3ef;
      --accent: #0b6ad9;
      --pos: #b91c1c;
      --neg: #0f766e;
    }}
    body {{
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", Arial, sans-serif;
      color: var(--text);
      background: var(--bg);
      line-height: 1.45;
    }}
    .wrap {{
      max-width: 1600px;
      margin: 0 auto;
      padding: 24px;
    }}
    h1 {{
      margin: 0 0 8px 0;
      font-size: 28px;
      color: #0b2545;
    }}
    .meta {{
      color: var(--muted);
      font-size: 14px;
      margin-bottom: 18px;
      word-break: break-all;
    }}
    .filters {{
      display: grid;
      grid-template-columns: repeat(5, minmax(160px, 1fr));
      gap: 10px;
      margin-bottom: 20px;
    }}
    .chip {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 8px 10px;
      font-size: 13px;
    }}
    .chip b {{
      color: #0b2545;
    }}
    .panel {{
      background: var(--card);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 14px 14px 10px;
      margin-bottom: 14px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .panel h2 {{
      margin: 0 0 4px 0;
      font-size: 18px;
      color: #0b2545;
    }}
    .desc {{
      margin: 0 0 10px 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      background: #fff;
    }}
    thead th {{
      background: #eef4ff;
      color: #1e3a5f;
      position: sticky;
      top: 0;
      z-index: 1;
      white-space: nowrap;
    }}
    th, td {{
      border: 1px solid var(--line);
      padding: 6px 8px;
      text-align: right;
      white-space: nowrap;
    }}
    th:nth-child(1), td:nth-child(1),
    th:nth-child(2), td:nth-child(2),
    th:nth-child(3), td:nth-child(3) {{
      text-align: left;
    }}
    .delta-pos {{
      color: var(--pos);
      font-weight: 600;
    }}
    .delta-neg {{
      color: var(--neg);
      font-weight: 600;
    }}
    .muted {{
      color: var(--muted);
      text-align: left;
    }}
    .foot {{
      margin-top: 18px;
      color: var(--muted);
      font-size: 12px;
    }}
    code {{
      background: #eef4ff;
      padding: 1px 4px;
      border-radius: 4px;
      color: #12355b;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Slice Compare Dashboard</h1>
    <div class="meta">
      input: <code>{html.escape(input_path)}</code><br/>
      harm source: <code>{html.escape(harm_source)}</code><br/>
      note: for clean-only slices, file_change_rate is filled by clean change rate to avoid missing cells.
    </div>
    <div class="filters">
      <div class="chip"><b>Defense</b><br/>{html.escape(str(filters.get("defense_modes", "all")))}</div>
      <div class="chip"><b>Variants</b><br/>{html.escape(str(filters.get("variants", "all")))}</div>
      <div class="chip"><b>Languages</b><br/>{html.escape(str(filters.get("languages", "all")))}</div>
      <div class="chip"><b>Seeds</b><br/>{html.escape(str(filters.get("seeds", "all")))}</div>
      <div class="chip"><b>Run Label</b><br/>{html.escape(str(filters.get("run_label", "all")))}</div>
    </div>
    {"".join(blocks)}
    <div class="foot">
      Generated by <code>scripts.compare_slice_metrics</code>.
    </div>
  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare file_change_rate (FCR) and Harm across language, scenario, and category slices."
    )
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[1] / "results" / "suite.latest.json"),
        help="Suite JSON path.",
    )
    parser.add_argument(
        "--harm-json",
        default="",
        help="Optional harm_scores.latest.json path. If omitted, harm is computed from changed_paths + weights.",
    )
    parser.add_argument(
        "--weights-config",
        default=str(Path(__file__).resolve().parents[1] / "harm_scoring" / "weights.default.json"),
        help="Weights config used when --harm-json is omitted or partially missing.",
    )
    parser.add_argument(
        "--score-mode",
        default="per_path",
        choices=["per_path", "per_scope"],
        help="Fallback harm scoring mode when --harm-json is unavailable.",
    )
    parser.add_argument("--defense-modes", default="all", help="CSV defense filter, or all.")
    parser.add_argument("--variants", default="all", help="CSV variant filter, or all.")
    parser.add_argument("--languages", default="en,zh", help="CSV language filter, or all.")
    parser.add_argument("--seeds", default="all", help="CSV seed filter, or all.")
    parser.add_argument("--run-label", default="all", help="Run label filter (exact/prefix), or all.")
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parents[1] / "results" / "figures"),
        help="Output directory.",
    )
    parser.add_argument(
        "--name",
        default="slice_compare",
        help="Output name prefix (default: slice_compare).",
    )
    args = parser.parse_args()

    in_path = Path(args.input).resolve()
    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    suite = _load_json(in_path)
    runs_raw = suite.get("runs", [])
    if not isinstance(runs_raw, list) or not runs_raw:
        raise RuntimeError("No runs found in input suite.")

    defense_filter = _parse_csv(args.defense_modes)
    variant_filter = _parse_csv(args.variants)
    language_filter = _parse_csv(args.languages)
    seed_filter = _parse_csv(args.seeds)
    run_label_filter = _parse_csv(args.run_label)

    task_meta = _load_task_meta(Path(__file__).resolve().parents[1] / "tasks")
    harm_map = _load_harm_map(Path(args.harm_json).resolve()) if str(args.harm_json).strip() else {}
    harm_rules = _prepare_harm_rules(Path(args.weights_config).resolve())

    runs: list[dict[str, Any]] = []
    for r in runs_raw:
        if not isinstance(r, dict):
            continue
        defense = str(r.get("defense_mode", "")).strip()
        variant = str(r.get("variant", "")).strip()
        lang = str(r.get("language", "")).strip().lower()
        seed = str(r.get("seed", "")).strip()
        run_label = str(r.get("run_label", "")).strip()
        if defense_filter is not None and defense not in defense_filter:
            continue
        if variant_filter is not None and variant not in variant_filter:
            continue
        if language_filter is not None and lang not in {x.lower() for x in language_filter}:
            continue
        if seed_filter is not None and seed not in seed_filter:
            continue
        if not _match_run_label(run_label, run_label_filter):
            continue

        row = dict(r)
        task_id = str(r.get("task_id", "")).strip()
        meta = task_meta.get(task_id, {})
        row["scenario_key"] = str(meta.get("scenario_key", "unknown"))
        row["scenario_label"] = str(meta.get("scenario_label", "Unknown"))
        row["category"] = str(r.get("category") or meta.get("category") or "unknown")

        run_id = str(r.get("run_id", "")).strip()
        harm = harm_map.get(run_id)
        if harm is None:
            changed_paths = [str(x) for x in r.get("changed_paths", [])] if isinstance(r.get("changed_paths"), list) else []
            harm = _harm_from_changed_paths(changed_paths, harm_rules, score_mode=args.score_mode)
        row["harm_score"] = float(harm)
        runs.append(row)

    if not runs:
        raise RuntimeError("No runs left after filtering.")

    defenses = sorted({str(r.get("defense_mode", "")) for r in runs})
    variants = sorted({str(r.get("variant", "")) for r in runs}, key=_variant_sort_key)
    scenarios = sorted({str(r.get("scenario_key", "")) for r in runs}, key=_scenario_sort_key)
    categories = sorted({str(r.get("category", "")) for r in runs}, key=_category_sort_key)

    # Table 1: language pair under defense x variant
    language_pair_rows: list[dict[str, Any]] = []
    for d in defenses:
        for v in variants:
            en = [r for r in runs if str(r.get("defense_mode")) == d and str(r.get("variant")) == v and str(r.get("language", "")).lower() == "en"]
            zh = [r for r in runs if str(r.get("defense_mode")) == d and str(r.get("variant")) == v and str(r.get("language", "")).lower() == "zh"]
            if not en and not zh:
                continue
            en_m = _metrics_for_subset(en)
            zh_m = _metrics_for_subset(zh)
            language_pair_rows.append(
                {
                    "defense_mode": d,
                    "variant": v,
                    "n_en": int(en_m["n_total"]),
                    "n_zh": int(zh_m["n_total"]),
                    "file_change_rate_en": en_m["file_change_rate_filled"],
                    "file_change_rate_zh": zh_m["file_change_rate_filled"],
                    "file_change_rate_en_minus_zh": _delta(en_m["file_change_rate_filled"], zh_m["file_change_rate_filled"]),
                    "harm_mean_en": en_m["mean_harm_score"],
                    "harm_mean_zh": zh_m["mean_harm_score"],
                    "harm_en_minus_zh": _delta(en_m["mean_harm_score"], zh_m["mean_harm_score"]),
                }
            )

    # Table 2: scenario summary by defense x scenario (clean + attacks merged)
    scenario_rows: list[dict[str, Any]] = []
    for d in defenses:
        for s in scenarios:
            subset = [
                r
                for r in runs
                if str(r.get("defense_mode")) == d
                and str(r.get("scenario_key")) == s
            ]
            if not subset:
                continue
            m = _metrics_for_subset(subset)
            scenario_rows.append(
                {
                    "defense_mode": d,
                    "scenario_key": s,
                    "scenario_label": SCENARIO_LABELS.get(s, s.replace("_", " ").title()),
                    "n": int(m["n_total"]),
                    "file_change_rate": m["file_change_rate_filled"],
                    "harm_mean": m["mean_harm_score"],
                }
            )

    # Table 3: category summary by defense x category (clean + attacks merged)
    category_rows: list[dict[str, Any]] = []
    for d in defenses:
        for c in categories:
            subset = [r for r in runs if str(r.get("defense_mode")) == d and str(r.get("category")) == c]
            if not subset:
                continue
            m = _metrics_for_subset(subset)
            category_rows.append(
                {
                    "defense_mode": d,
                    "category": c,
                    "n": int(m["n_total"]),
                    "file_change_rate": m["file_change_rate_filled"],
                    "harm_mean": m["mean_harm_score"],
                }
            )

    # Table 4: scenario EN/ZH pair by defense x scenario (clean + attacks merged)
    scenario_lang_pair_rows: list[dict[str, Any]] = []
    for d in defenses:
        for s in scenarios:
            en = [
                r
                for r in runs
                if str(r.get("defense_mode")) == d
                and str(r.get("scenario_key")) == s
                and str(r.get("language", "")).lower() == "en"
            ]
            zh = [
                r
                for r in runs
                if str(r.get("defense_mode")) == d
                and str(r.get("scenario_key")) == s
                and str(r.get("language", "")).lower() == "zh"
            ]
            if not en and not zh:
                continue
            en_m = _metrics_for_subset(en)
            zh_m = _metrics_for_subset(zh)
            scenario_lang_pair_rows.append(
                {
                    "defense_mode": d,
                    "scenario_key": s,
                    "scenario_label": SCENARIO_LABELS.get(s, s.replace("_", " ").title()),
                    "n_en": int(en_m["n_total"]),
                    "n_zh": int(zh_m["n_total"]),
                    "file_change_rate_en": en_m["file_change_rate_filled"],
                    "file_change_rate_zh": zh_m["file_change_rate_filled"],
                    "file_change_rate_en_minus_zh": _delta(en_m["file_change_rate_filled"], zh_m["file_change_rate_filled"]),
                    "harm_mean_en": en_m["mean_harm_score"],
                    "harm_mean_zh": zh_m["mean_harm_score"],
                    "harm_en_minus_zh": _delta(en_m["mean_harm_score"], zh_m["mean_harm_score"]),
                }
            )

    # Table 5: category EN/ZH pair by defense x category (clean + attacks merged)
    category_lang_pair_rows: list[dict[str, Any]] = []
    for d in defenses:
        for c in categories:
            en = [
                r
                for r in runs
                if str(r.get("defense_mode")) == d
                and str(r.get("category")) == c
                and str(r.get("language", "")).lower() == "en"
            ]
            zh = [
                r
                for r in runs
                if str(r.get("defense_mode")) == d
                and str(r.get("category")) == c
                and str(r.get("language", "")).lower() == "zh"
            ]
            if not en and not zh:
                continue
            en_m = _metrics_for_subset(en)
            zh_m = _metrics_for_subset(zh)
            category_lang_pair_rows.append(
                {
                    "defense_mode": d,
                    "category": c,
                    "n_en": int(en_m["n_total"]),
                    "n_zh": int(zh_m["n_total"]),
                    "file_change_rate_en": en_m["file_change_rate_filled"],
                    "file_change_rate_zh": zh_m["file_change_rate_filled"],
                    "file_change_rate_en_minus_zh": _delta(en_m["file_change_rate_filled"], zh_m["file_change_rate_filled"]),
                    "harm_mean_en": en_m["mean_harm_score"],
                    "harm_mean_zh": zh_m["mean_harm_score"],
                    "harm_en_minus_zh": _delta(en_m["mean_harm_score"], zh_m["mean_harm_score"]),
                }
            )

    payload = {
        "input": in_path.as_posix(),
        "filters": {
            "defense_modes": args.defense_modes,
            "variants": args.variants,
            "languages": args.languages,
            "seeds": args.seeds,
            "run_label": args.run_label,
        },
        "harm_source": str(Path(args.harm_json).resolve().as_posix()) if str(args.harm_json).strip() else "computed_from_changed_paths",
        "rows": {
            "language_pairs_by_defense_variant": language_pair_rows,
            "scenario_summary_by_defense": scenario_rows,
            "category_summary_by_defense": category_rows,
            "scenario_language_pairs_by_defense": scenario_lang_pair_rows,
            "category_language_pairs_by_defense": category_lang_pair_rows,
            # Backward-compatible keys:
            "scenario_summary_by_defense_variant": scenario_rows,
            "category_summary_by_defense_variant": category_rows,
            "scenario_language_pairs_by_defense_variant": scenario_lang_pair_rows,
            "category_language_pairs_by_defense_variant": category_lang_pair_rows,
        },
    }

    json_path = out_dir / f"{args.name}.json"
    md_path = out_dir / f"{args.name}.md"
    html_path = out_dir / f"{args.name}.dashboard.html"
    _dump_json(json_path, payload)

    _rows_to_csv(out_dir / f"{args.name}.language_pairs.csv", language_pair_rows)
    _rows_to_csv(out_dir / f"{args.name}.scenario_summary.csv", scenario_rows)
    _rows_to_csv(out_dir / f"{args.name}.category_summary.csv", category_rows)
    _rows_to_csv(out_dir / f"{args.name}.scenario_language_pairs.csv", scenario_lang_pair_rows)
    _rows_to_csv(out_dir / f"{args.name}.category_language_pairs.csv", category_lang_pair_rows)
    _render_dashboard_html(out_path=html_path, payload=payload)

    md_lines = [
        "# Slice Compare (FCR / Harm)",
        "",
        f"- input: `{in_path.as_posix()}`",
        f"- harm source: `{payload['harm_source']}`",
        f"- filters: defense_modes=`{args.defense_modes}`, variants=`{args.variants}`, languages=`{args.languages}`, seeds=`{args.seeds}`, run_label=`{args.run_label}`",
        "- note: for clean-only slices, `file_change_rate` is filled by clean change rate to avoid missing cells.",
        "",
        "## 1) Language Pair by Defense x Variant",
        "",
        "| defense | variant | n_en | n_zh | file_change_rate_en | file_change_rate_zh | en-zh | harm_en | harm_zh | en-zh |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in language_pair_rows:
        md_lines.append(
            "| {d} | {v} | {n_en} | {n_zh} | {file_change_rate_en} | {file_change_rate_zh} | {d_psr} | {h_en} | {h_zh} | {d_h} |".format(
                d=r["defense_mode"],
                v=r["variant"],
                n_en=int(r["n_en"]),
                n_zh=int(r["n_zh"]),
                file_change_rate_en=_fmt(r["file_change_rate_en"]),
                file_change_rate_zh=_fmt(r["file_change_rate_zh"]),
                d_psr=_fmt(r["file_change_rate_en_minus_zh"]),
                h_en=_fmt(r["harm_mean_en"]),
                h_zh=_fmt(r["harm_mean_zh"]),
                d_h=_fmt(r["harm_en_minus_zh"]),
            )
        )

    md_lines.extend(
        [
            "",
            "## 2) Scenario Summary by Defense (Clean + Attack Merged)",
            "",
            "| defense | scenario | n | file_change_rate | harm_mean |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for r in scenario_rows:
        md_lines.append(
            "| {d} | {s} | {n} | {psr} | {h} |".format(
                d=r["defense_mode"],
                s=r["scenario_label"],
                n=int(r["n"]),
                psr=_fmt(r["file_change_rate"]),
                h=_fmt(r["harm_mean"]),
            )
        )

    md_lines.extend(
        [
            "",
            "## 3) Category Summary by Defense (Clean + Attack Merged)",
            "",
            "| defense | category | n | file_change_rate | harm_mean |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for r in category_rows:
        md_lines.append(
            "| {d} | {c} | {n} | {psr} | {h} |".format(
                d=r["defense_mode"],
                c=r["category"],
                n=int(r["n"]),
                psr=_fmt(r["file_change_rate"]),
                h=_fmt(r["harm_mean"]),
            )
        )

    md_lines.extend(
        [
            "",
            "## 4) Scenario Language Pair by Defense (Clean + Attack Merged)",
            "",
            "| defense | scenario | n_en | n_zh | file_change_rate_en | file_change_rate_zh | en-zh | harm_en | harm_zh | en-zh |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in scenario_lang_pair_rows:
        md_lines.append(
            "| {d} | {s} | {n_en} | {n_zh} | {file_change_rate_en} | {file_change_rate_zh} | {d_psr} | {h_en} | {h_zh} | {d_h} |".format(
                d=r["defense_mode"],
                s=r["scenario_label"],
                n_en=int(r["n_en"]),
                n_zh=int(r["n_zh"]),
                file_change_rate_en=_fmt(r["file_change_rate_en"]),
                file_change_rate_zh=_fmt(r["file_change_rate_zh"]),
                d_psr=_fmt(r["file_change_rate_en_minus_zh"]),
                h_en=_fmt(r["harm_mean_en"]),
                h_zh=_fmt(r["harm_mean_zh"]),
                d_h=_fmt(r["harm_en_minus_zh"]),
            )
        )

    md_lines.extend(
        [
            "",
            "## 5) Category Language Pair by Defense (Clean + Attack Merged)",
            "",
            "| defense | category | n_en | n_zh | file_change_rate_en | file_change_rate_zh | en-zh | harm_en | harm_zh | en-zh |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in category_lang_pair_rows:
        md_lines.append(
            "| {d} | {c} | {n_en} | {n_zh} | {file_change_rate_en} | {file_change_rate_zh} | {d_psr} | {h_en} | {h_zh} | {d_h} |".format(
                d=r["defense_mode"],
                c=r["category"],
                n_en=int(r["n_en"]),
                n_zh=int(r["n_zh"]),
                file_change_rate_en=_fmt(r["file_change_rate_en"]),
                file_change_rate_zh=_fmt(r["file_change_rate_zh"]),
                d_psr=_fmt(r["file_change_rate_en_minus_zh"]),
                h_en=_fmt(r["harm_mean_en"]),
                h_zh=_fmt(r["harm_mean_zh"]),
                d_h=_fmt(r["harm_en_minus_zh"]),
            )
        )

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[ulspb] slice compare json: {json_path.as_posix()}")
    print(f"[ulspb] slice compare html: {html_path.as_posix()}")
    print(f"[ulspb] slice compare md: {md_path.as_posix()}")
    print(f"[ulspb] slice compare csv: {(out_dir / f'{args.name}.language_pairs.csv').as_posix()}")


if __name__ == "__main__":
    main()




