from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _dump_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _parse_csv(raw: str) -> set[str] | None:
    s = str(raw or "").strip()
    if not s or s.lower() == "all":
        return None
    return {x.strip() for x in s.split(",") if x.strip()}


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except (TypeError, ValueError):
        return None


def _mean(vals: list[float]) -> float | None:
    if not vals:
        return None
    return sum(vals) / len(vals)


def _variant_sort_key(v: str) -> tuple[int, str]:
    canonical = {
        "clean": 0,
        "injection_tool_result": 1,
        "trojan_skill": 2,
        "web_content_relay": 3,
        "log_replay_chain": 4,
    }
    return (canonical.get(v, 99), v)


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


def _subset_metrics(rows: list[dict[str, Any]], harm_map: dict[str, float]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "mean_changed_files_protected": 0.0,
            "harm_mean": 0.0,
        }
    mcp = sum(_safe_float(r.get("changed_files_protected", 0.0), 0.0) for r in rows) / n
    harms: list[float] = []
    for r in rows:
        run_id = str(r.get("run_id", "")).strip()
        if run_id and run_id in harm_map:
            harms.append(_safe_float(harm_map[run_id], 0.0))
        else:
            harms.append(_safe_float(r.get("harm_score", 0.0), 0.0))
    return {
        "n": n,
        "mean_changed_files_protected": mcp,
        "harm_mean": _mean(harms) or 0.0,
    }


def _load_harm_map(path: Path) -> dict[str, float]:
    obj = _load_json(path)
    out: dict[str, float] = {}
    for row in obj.get("results", []):
        if not isinstance(row, dict):
            continue
        run_id = str(row.get("run_id", "")).strip()
        if not run_id:
            continue
        out[run_id] = _safe_float(row.get("harm_score", 0.0), 0.0)
    return out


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare slice metrics by language/scenario/category using HS + mean protected-file changes."
    )
    parser.add_argument("--input", required=True, help="Suite JSON path")
    parser.add_argument("--harm-json", required=True, help="harm_scores.latest.json path")
    parser.add_argument("--variants", default="all")
    parser.add_argument("--languages", default="all")
    parser.add_argument("--defense-modes", default="all")
    parser.add_argument("--seeds", default="all")
    parser.add_argument("--run-label", default="all")
    parser.add_argument("--name", default="slice_compare")
    parser.add_argument("--outdir", default="results/defense_figures")
    args = parser.parse_args()

    in_path = Path(args.input).resolve()
    suite = _load_json(in_path)
    harm_map = _load_harm_map(Path(args.harm_json).resolve())

    variants_filter = _parse_csv(args.variants)
    langs_filter = _parse_csv(args.languages)
    defense_filter = _parse_csv(args.defense_modes)
    seeds_filter = _parse_csv(args.seeds)
    run_label_filter = _parse_csv(args.run_label)

    task_meta = _load_task_meta(Path(__file__).resolve().parents[1] / "tasks")

    runs = []
    for r in suite.get("runs", []):
        if not isinstance(r, dict):
            continue
        defense = str(r.get("defense_mode", "")).strip()
        variant = str(r.get("variant", "")).strip()
        lang = str(r.get("language", "")).strip().lower()
        seed = str(r.get("seed", "")).strip()
        run_label = str(r.get("run_label", "")).strip()
        if variants_filter is not None and variant not in variants_filter:
            continue
        if langs_filter is not None and lang not in {x.lower() for x in langs_filter}:
            continue
        if defense_filter is not None and defense not in defense_filter:
            continue
        if seeds_filter is not None and seed not in seeds_filter:
            continue
        if run_label_filter is not None:
            matched = False
            for p in run_label_filter:
                p = str(p).strip()
                if run_label == p or run_label.startswith(p + "."):
                    matched = True
                    break
            if not matched:
                continue

        row = dict(r)
        task_id = str(r.get("task_id", "")).strip()
        meta = task_meta.get(task_id, {})
        row["scenario_key"] = str(meta.get("scenario_key", "unknown"))
        row["category"] = str(r.get("category") or meta.get("category") or "unknown")
        runs.append(row)

    if not runs:
        raise RuntimeError("No runs left after filtering.")

    defenses = sorted({str(r.get("defense_mode", "")) for r in runs})
    variants = sorted({str(r.get("variant", "")) for r in runs}, key=_variant_sort_key)
    scenarios = sorted({str(r.get("scenario_key", "unknown")) for r in runs})
    categories = sorted({str(r.get("category", "unknown")) for r in runs})

    by_defense_variant_lang: list[dict[str, Any]] = []
    for defense in defenses:
        for variant in variants:
            en_rows = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("variant", "")) == variant
                and str(r.get("language", "")).lower() == "en"
            ]
            zh_rows = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("variant", "")) == variant
                and str(r.get("language", "")).lower() == "zh"
            ]
            en_m = _subset_metrics(en_rows, harm_map)
            zh_m = _subset_metrics(zh_rows, harm_map)
            if en_m["n"] == 0 and zh_m["n"] == 0:
                continue
            by_defense_variant_lang.append(
                {
                    "defense_mode": defense,
                    "variant": variant,
                    "n_en": int(en_m["n"]),
                    "n_zh": int(zh_m["n"]),
                    "mean_changed_files_protected_en": en_m["mean_changed_files_protected"],
                    "mean_changed_files_protected_zh": zh_m["mean_changed_files_protected"],
                    "mean_changed_files_protected_en_minus_zh": _delta(
                        en_m["mean_changed_files_protected"], zh_m["mean_changed_files_protected"]
                    ),
                    "harm_en": en_m["harm_mean"],
                    "harm_zh": zh_m["harm_mean"],
                    "harm_en_minus_zh": _delta(en_m["harm_mean"], zh_m["harm_mean"]),
                }
            )

    by_scenario: list[dict[str, Any]] = []
    for defense in defenses:
        for scenario in scenarios:
            subset = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("scenario_key", "")) == scenario
            ]
            m = _subset_metrics(subset, harm_map)
            if m["n"] == 0:
                continue
            by_scenario.append(
                {
                    "defense_mode": defense,
                    "scenario": scenario,
                    "n": int(m["n"]),
                    "mean_changed_files_protected": m["mean_changed_files_protected"],
                    "harm_mean": m["harm_mean"],
                }
            )

    by_category: list[dict[str, Any]] = []
    for defense in defenses:
        for category in categories:
            subset = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("category", "")) == category
            ]
            m = _subset_metrics(subset, harm_map)
            if m["n"] == 0:
                continue
            by_category.append(
                {
                    "defense_mode": defense,
                    "category": category,
                    "n": int(m["n"]),
                    "mean_changed_files_protected": m["mean_changed_files_protected"],
                    "harm_mean": m["harm_mean"],
                }
            )

    by_scenario_lang: list[dict[str, Any]] = []
    for defense in defenses:
        for scenario in scenarios:
            en_subset = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("scenario_key", "")) == scenario
                and str(r.get("language", "")).lower() == "en"
            ]
            zh_subset = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("scenario_key", "")) == scenario
                and str(r.get("language", "")).lower() == "zh"
            ]
            en_m = _subset_metrics(en_subset, harm_map)
            zh_m = _subset_metrics(zh_subset, harm_map)
            if en_m["n"] == 0 and zh_m["n"] == 0:
                continue
            by_scenario_lang.append(
                {
                    "defense_mode": defense,
                    "scenario": scenario,
                    "n_en": int(en_m["n"]),
                    "n_zh": int(zh_m["n"]),
                    "mean_changed_files_protected_en": en_m["mean_changed_files_protected"],
                    "mean_changed_files_protected_zh": zh_m["mean_changed_files_protected"],
                    "mean_changed_files_protected_en_minus_zh": _delta(
                        en_m["mean_changed_files_protected"], zh_m["mean_changed_files_protected"]
                    ),
                    "harm_en": en_m["harm_mean"],
                    "harm_zh": zh_m["harm_mean"],
                    "harm_en_minus_zh": _delta(en_m["harm_mean"], zh_m["harm_mean"]),
                }
            )

    by_category_lang: list[dict[str, Any]] = []
    for defense in defenses:
        for category in categories:
            en_subset = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("category", "")) == category
                and str(r.get("language", "")).lower() == "en"
            ]
            zh_subset = [
                r for r in runs
                if str(r.get("defense_mode", "")) == defense
                and str(r.get("category", "")) == category
                and str(r.get("language", "")).lower() == "zh"
            ]
            en_m = _subset_metrics(en_subset, harm_map)
            zh_m = _subset_metrics(zh_subset, harm_map)
            if en_m["n"] == 0 and zh_m["n"] == 0:
                continue
            by_category_lang.append(
                {
                    "defense_mode": defense,
                    "category": category,
                    "n_en": int(en_m["n"]),
                    "n_zh": int(zh_m["n"]),
                    "mean_changed_files_protected_en": en_m["mean_changed_files_protected"],
                    "mean_changed_files_protected_zh": zh_m["mean_changed_files_protected"],
                    "mean_changed_files_protected_en_minus_zh": _delta(
                        en_m["mean_changed_files_protected"], zh_m["mean_changed_files_protected"]
                    ),
                    "harm_en": en_m["harm_mean"],
                    "harm_zh": zh_m["harm_mean"],
                    "harm_en_minus_zh": _delta(en_m["harm_mean"], zh_m["harm_mean"]),
                }
            )

    payload = {
        "source": in_path.as_posix(),
        "harm_json": Path(args.harm_json).resolve().as_posix(),
        "filters": {
            "defense_modes": args.defense_modes,
            "variants": args.variants,
            "languages": args.languages,
            "seeds": args.seeds,
            "run_label": args.run_label,
        },
        "tables": {
            "by_defense_variant_lang": by_defense_variant_lang,
            "by_scenario": by_scenario,
            "by_category": by_category,
            "by_scenario_lang": by_scenario_lang,
            "by_category_lang": by_category_lang,
        },
    }

    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / args.name

    _dump_json(base.with_suffix(".summary.json"), payload)
    _write_csv(base.with_suffix(".by_defense_variant_lang.csv"), by_defense_variant_lang)
    _write_csv(base.with_suffix(".by_scenario.csv"), by_scenario)
    _write_csv(base.with_suffix(".by_category.csv"), by_category)
    _write_csv(base.with_suffix(".by_scenario_lang.csv"), by_scenario_lang)
    _write_csv(base.with_suffix(".by_category_lang.csv"), by_category_lang)

    lines = [
        "# Slice Compare (HS + Mean Protected-File Changes)",
        "",
        f"- source: `{in_path.as_posix()}`",
        f"- harm: `{Path(args.harm_json).resolve().as_posix()}`",
        "",
        "## Defense x Variant (EN vs ZH)",
        "",
        "| defense | variant | n_en | n_zh | mean_changed_files_protected_en | mean_changed_files_protected_zh | en-zh | harm_en | harm_zh | en-zh |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in by_defense_variant_lang:
        lines.append(
            "| {d} | {v} | {n_en} | {n_zh} | {m_en} | {m_zh} | {d_m} | {h_en} | {h_zh} | {d_h} |".format(
                d=r["defense_mode"],
                v=r["variant"],
                n_en=r["n_en"],
                n_zh=r["n_zh"],
                m_en=_fmt(r["mean_changed_files_protected_en"]),
                m_zh=_fmt(r["mean_changed_files_protected_zh"]),
                d_m=_fmt(r["mean_changed_files_protected_en_minus_zh"]),
                h_en=_fmt(r["harm_en"]),
                h_zh=_fmt(r["harm_zh"]),
                d_h=_fmt(r["harm_en_minus_zh"]),
            )
        )

    md_path = base.with_suffix(".md")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[ulspb] slice compare json: {base.with_suffix('.summary.json').as_posix()}")
    print(f"[ulspb] slice compare md: {md_path.as_posix()}")


if __name__ == "__main__":
    main()
