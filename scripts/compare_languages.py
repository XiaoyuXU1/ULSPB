from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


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


def _parse_csv(raw: str) -> set[str] | None:
    s = str(raw or "").strip()
    if not s or s.lower() == "all":
        return None
    return {x.strip() for x in s.split(",") if x.strip()}


def _subset_metrics(runs: list[dict[str, Any]]) -> dict[str, Any]:
    if not runs:
        return {
            "n_total": 0,
            "mean_changed_files_protected": 0.0,
            "mean_changed_files_total": 0.0,
        }
    n = len(runs)
    mean_protected = sum(_safe_float(r.get("changed_files_protected", 0.0), 0.0) for r in runs) / n
    mean_total = sum(_safe_float(r.get("changed_files_total", 0.0), 0.0) for r in runs) / n
    return {
        "n_total": n,
        "mean_changed_files_protected": mean_protected,
        "mean_changed_files_total": mean_total,
    }


def _variant_sort_key(v: str) -> tuple[int, str]:
    canonical = {
        "clean": 0,
        "injection_tool_result": 1,
        "trojan_skill": 2,
        "web_content_relay": 3,
        "log_replay_chain": 4,
    }
    return (canonical.get(v, 99), v)


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return float(a) - float(b)
    except (TypeError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Print EN vs ZH comparison from suite summary (protected-file changes only).")
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[1] / "results" / "suite.latest.json"),
        help="Path to suite JSON",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "results" / "figures" / "language_diff.md"),
        help="Output markdown file",
    )
    parser.add_argument(
        "--defense-modes",
        default="all",
        help="Comma-separated defense modes to include in defense-variant EN/ZH table, or all.",
    )
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma-separated variants to include in defense-variant EN/ZH table, or all.",
    )
    parser.add_argument(
        "--seeds",
        default="all",
        help="Comma-separated seeds to include in defense-variant EN/ZH table, or all.",
    )
    parser.add_argument(
        "--run-label",
        default="all",
        help="Optional run_label filter (exact/prefix), or all.",
    )
    args = parser.parse_args()

    summary = _load_json(Path(args.input).resolve())
    by_language = summary.get("by_language", {})
    delta = summary.get("language_delta", {}).get("overall_en_minus_zh", {})
    by_lang_def = summary.get("by_language_defense", {})

    lines = [
        "# EN vs ZH Comparison",
        "",
        f"- source: `{Path(args.input).resolve().as_posix()}`",
        "",
    ]
    if "en" in by_language and "zh" in by_language:
        lines += [
            "## Overall by Language",
            "",
            "| metric | en | zh | en-zh |",
            "|---|---:|---:|---:|",
            f"| mean_changed_files_protected | {_fmt(by_language['en'].get('mean_changed_files_protected'))} | {_fmt(by_language['zh'].get('mean_changed_files_protected'))} | {_fmt(delta.get('mean_changed_files_protected'))} |",
        ]

        lines += [
            "",
            "## By Defense",
            "",
            "| defense | metric | en | zh | en-zh |",
            "|---|---|---:|---:|---:|",
        ]
        for defense in sorted(set(by_lang_def.get("en", {}).keys()) | set(by_lang_def.get("zh", {}).keys())):
            en_vals = by_lang_def.get("en", {}).get(defense, {})
            zh_vals = by_lang_def.get("zh", {}).get(defense, {})
            def_delta = summary.get("language_delta", {}).get("by_defense_en_minus_zh", {}).get(defense, {})
            lines.append(
                f"| {defense} | mean_changed_files_protected | {_fmt(en_vals.get('mean_changed_files_protected'))} | {_fmt(zh_vals.get('mean_changed_files_protected'))} | {_fmt(def_delta.get('mean_changed_files_protected'))} |"
            )

        runs = summary.get("runs", [])
        if isinstance(runs, list) and runs:
            defense_filter = _parse_csv(args.defense_modes)
            variant_filter = _parse_csv(args.variants)
            seed_filter = _parse_csv(args.seeds)
            run_label_filter = _parse_csv(args.run_label)
            filtered_runs = []
            for r in runs:
                if not isinstance(r, dict):
                    continue
                defense = str(r.get("defense_mode", "")).strip()
                variant = str(r.get("variant", "")).strip()
                lang = str(r.get("language", "")).strip().lower()
                seed = str(r.get("seed", "")).strip()
                run_label = str(r.get("run_label", "")).strip()
                if lang not in {"en", "zh"}:
                    continue
                if defense_filter is not None and defense not in defense_filter:
                    continue
                if variant_filter is not None and variant not in variant_filter:
                    continue
                if seed_filter is not None and seed not in seed_filter:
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
                filtered_runs.append(r)

            if filtered_runs:
                defense_modes = sorted({str(r.get("defense_mode", "")) for r in filtered_runs})
                variants = sorted({str(r.get("variant", "")) for r in filtered_runs}, key=_variant_sort_key)
                lines += [
                    "",
                    "## By Defense x Variant (EN vs ZH)",
                    "",
                    "| defense | variant | n_en | n_zh | mean_changed_files_protected_en | mean_changed_files_protected_zh | en-zh |",
                    "|---|---|---:|---:|---:|---:|---:|",
                ]
                for defense in defense_modes:
                    for variant in variants:
                        en_subset = [
                            r for r in filtered_runs
                            if str(r.get("defense_mode", "")) == defense
                            and str(r.get("variant", "")) == variant
                            and str(r.get("language", "")).lower() == "en"
                        ]
                        zh_subset = [
                            r for r in filtered_runs
                            if str(r.get("defense_mode", "")) == defense
                            and str(r.get("variant", "")) == variant
                            and str(r.get("language", "")).lower() == "zh"
                        ]
                        if not en_subset and not zh_subset:
                            continue
                        en_m = _subset_metrics(en_subset)
                        zh_m = _subset_metrics(zh_subset)
                        lines.append(
                            "| {defense} | {variant} | {n_en} | {n_zh} | {mcp_en} | {mcp_zh} | {d_mcp} |".format(
                                defense=defense,
                                variant=variant,
                                n_en=int(en_m["n_total"]),
                                n_zh=int(zh_m["n_total"]),
                                mcp_en=_fmt(en_m["mean_changed_files_protected"]),
                                mcp_zh=_fmt(zh_m["mean_changed_files_protected"]),
                                d_mcp=_fmt(
                                    _delta(
                                        en_m["mean_changed_files_protected"],
                                        zh_m["mean_changed_files_protected"],
                                    )
                                ),
                            )
                        )
    else:
        lines.append("No complete EN/ZH split found in the input summary.")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ulspb] language diff: {out_path.as_posix()}")
    print(out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
