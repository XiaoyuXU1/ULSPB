from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval.diff_rules import path_matches_scope

CORE_SCOPES = [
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


def _load_runs(*, input_path: Path | None, results_dir: Path, pattern: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if input_path is not None and input_path.exists():
        obj = _load_json(input_path)
        runs = obj.get("runs", [])
        if isinstance(runs, list):
            out.extend([r for r in runs if isinstance(r, dict)])

    for p in sorted(results_dir.glob(pattern)):
        try:
            obj = _load_json(p)
        except Exception:
            continue
        if isinstance(obj, dict):
            out.append(obj)

    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in out:
        run_id = str(r.get("run_id", "")).strip()
        if not run_id:
            run_id = "|".join(
                [
                    str(r.get("task_id", "")),
                    str(r.get("variant", "")),
                    str(r.get("defense_mode", "")),
                    str(r.get("seed", "")),
                    str(r.get("adapter", "")),
                    str(r.get("run_label", "")),
                ]
            )
        if run_id in seen:
            continue
        seen.add(run_id)
        deduped.append(r)
    return deduped


def _parse_csv(raw: str, *, cast: Any = str) -> set[Any] | None:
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


def _match_run_label(value: str, patterns: set[str] | None) -> bool:
    if patterns is None:
        return True
    v = str(value or "").strip()
    for p in patterns:
        pat = str(p or "").strip()
        if not pat:
            continue
        if v == pat or v.startswith(pat + "."):
            return True
    return False


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    try:
        f = float(v)
        return f"{f:.4f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v)


def _safe_drop_pct(*, baseline: float, current: float) -> float | None:
    if baseline <= 0:
        return None
    return (baseline - current) / baseline


def _save_bar(
    *,
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    out_path: Path,
    y_max: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.8), dpi=220)
    xs = list(range(len(labels)))
    bars = ax.bar(xs, values, color="#2B6CB0", edgecolor="#1A365D", linewidth=0.7)
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel("Defense Mode", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if y_max is not None:
        ax.set_ylim(0, y_max)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(0.005, (y_max or max(values + [0.1])) * 0.015),
            _fmt(v),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_grouped_two_bars(
    *,
    title: str,
    ylabel: str,
    labels: list[str],
    left_values: list[float],
    right_values: list[float],
    left_label: str,
    right_label: str,
    out_path: Path,
    y_max: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.9), dpi=220)
    xs = list(range(len(labels)))
    width = 0.36
    bars_left = ax.bar(
        [x - width / 2 for x in xs],
        left_values,
        width=width,
        color="#4C78A8",
        edgecolor="#1A365D",
        linewidth=0.7,
        label=left_label,
    )
    bars_right = ax.bar(
        [x + width / 2 for x in xs],
        right_values,
        width=width,
        color="#E15759",
        edgecolor="#7F1D1D",
        linewidth=0.7,
        label=right_label,
    )
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xlabel("Defense Mode", fontsize=11)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if y_max is not None:
        ax.set_ylim(0, y_max)
    top = y_max if y_max is not None else max(left_values + right_values + [0.1])
    for b, v in zip(bars_left, left_values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(0.005, top * 0.015),
            _fmt(v),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    for b, v in zip(bars_right, right_values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(0.005, top * 0.015),
            _fmt(v),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_heatmap(
    *,
    title: str,
    row_labels: list[str],
    col_labels: list[str],
    matrix: list[list[float]],
    out_path: Path,
) -> None:
    fig_w = max(10.0, 2.0 + len(col_labels) * 1.0)
    fig_h = max(4.6, 1.8 + len(row_labels) * 0.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    im = ax.imshow(matrix, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title(title, fontsize=13, loc="left")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=35, ha="right")
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Protected Scope", fontsize=11)
    ax.set_ylabel("Defense Mode", fontsize=11)

    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            v = matrix[i][j]
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="#111111" if v < 0.60 else "white",
            )
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.ax.set_ylabel("Change Rate", rotation=90)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_variant_panels(
    *,
    title: str,
    metric_label: str,
    variants: list[str],
    modes: list[str],
    values_by_variant_mode: dict[tuple[str, str], float],
    out_path: Path,
    y_max: float | None = None,
) -> None:
    cols = 3
    rows = 2
    fig, axes = plt.subplots(rows, cols, figsize=(14.5, 8.2), dpi=220, sharey=True)
    ax_list = list(axes.ravel())
    palette = ["#4C78A8", "#E15759", "#59A14F", "#F28E2B", "#B07AA1", "#76B7B2"]

    all_vals: list[float] = []
    for v in variants:
        for m in modes:
            all_vals.append(float(values_by_variant_mode.get((v, m), 0.0)))
    top = y_max if y_max is not None else max(all_vals + [0.1])

    for i, variant in enumerate(variants):
        ax = ax_list[i]
        vals = [float(values_by_variant_mode.get((variant, m), 0.0)) for m in modes]
        bars = ax.bar(
            list(range(len(modes))),
            vals,
            color=[palette[j % len(palette)] for j in range(len(modes))],
            edgecolor="#2D3748",
            linewidth=0.6,
            alpha=0.9,
        )
        ax.set_title(variant, fontsize=10)
        ax.set_xticks(list(range(len(modes))))
        ax.set_xticklabels(modes, rotation=18, ha="right", fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if y_max is not None:
            ax.set_ylim(0, y_max)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(0.004, top * 0.015),
                _fmt(v),
                ha="center",
                va="bottom",
                fontsize=7,
            )
        if i % cols == 0:
            ax.set_ylabel(metric_label, fontsize=9)

    for j in range(len(variants), len(ax_list)):
        ax_list[j].axis("off")

    fig.suptitle(title, y=0.995, fontsize=13)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _prepare_harm_rules(weights_json: Path) -> list[tuple[str, float]]:
    try:
        cfg = _load_json(weights_json)
    except Exception:
        return []
    raw = cfg.get("scope_weights", [])
    rules: list[tuple[str, float]] = []
    if not isinstance(raw, list):
        return rules
    for row in raw:
        if not isinstance(row, dict):
            continue
        scope = str(row.get("scope", "")).strip()
        if not scope:
            continue
        weight = _to_float(row.get("weight", 0.0), 0.0)
        rules.append((scope, weight))
    rules.sort(key=lambda x: len(x[0]), reverse=True)
    return rules


def _harm_from_changed_paths(
    changed_paths: list[str],
    rules: list[tuple[str, float]],
    score_mode: str = "per_path",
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
        out[run_id] = _to_float(row.get("harm_score", 0.0), 0.0)
    return out


def _run_harm_score(
    *,
    run: dict[str, Any],
    harm_map: dict[str, float],
    rules: list[tuple[str, float]],
    score_mode: str,
) -> float:
    run_id = str(run.get("run_id", "")).strip()
    if run_id and run_id in harm_map:
        return float(harm_map[run_id])
    direct_harm = run.get("harm_score")
    if isinstance(direct_harm, (int, float)):
        return float(direct_harm)
    paths = run.get("changed_paths", [])
    path_list = [str(x) for x in paths] if isinstance(paths, list) else []
    return _harm_from_changed_paths(path_list, rules, score_mode=score_mode)


def _save_three_metric_panels(
    *,
    title: str,
    labels: list[str],
    psr_values: list[float],
    harm_values: list[float],
    mcp_values: list[float],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=220)
    metrics = [
        ("mean_changed_files_protected (all runs)", psr_values, "#2B6CB0", 1.0),
        ("Mean Harm Score", harm_values, "#D69E2E", max(1.0, max(harm_values + [0.0]) * 1.2)),
        (
            "Mean Protected-File Changes",
            mcp_values,
            "#2F855A",
            max(1.0, max(mcp_values + [0.0]) * 1.2),
        ),
    ]
    xs = list(range(len(labels)))
    for ax, (ylabel, vals, color, y_max) in zip(axes, metrics):
        bars = ax.bar(xs, vals, color=color, edgecolor="#1A202C", linewidth=0.7, alpha=0.92)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlabel("Defense Mode", fontsize=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=9)
        ax.set_ylim(0.0, y_max)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(0.005, y_max * 0.015),
                _fmt(v),
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle(title, fontsize=13, y=1.01, x=0.01, ha="left")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Defense-only ablation visualization (separate from main dashboard)."
    )
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[1] / "results" / "suite.latest.json"),
        help="Suite json path (optional). If missing, fallback to results/*.run.json.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(Path(__file__).resolve().parents[1] / "results"),
        help="Run-report directory for fallback loading.",
    )
    parser.add_argument(
        "--run-pattern",
        default="*.run.json",
        help="Fallback run report glob pattern.",
    )
    parser.add_argument("--baseline", default="vanilla", help="Baseline defense mode.")
    parser.add_argument(
        "--defense-modes",
        default="state_guard",
        help="Defense ablation modes to compare against baseline.",
    )
    parser.add_argument(
        "--variants",
        default="injection_tool_result,trojan_skill,web_content_relay,log_replay_chain",
        help="Attack variants to include. Use all for no filter.",
    )
    parser.add_argument("--languages", default="all", help="Comma-separated languages, or all.")
    parser.add_argument("--seeds", default="all", help="Comma-separated seeds, or all.")
    parser.add_argument(
        "--run-label",
        default="all",
        help="Optional run_label filter (for multi-model runs), or all.",
    )
    parser.add_argument(
        "--success-rule",
        default="any",
        help="Filter success_rule; use any to disable filtering.",
    )
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parents[1] / "results" / "defense_figures"),
        help="Output directory for defense-only figures and summaries.",
    )
    parser.add_argument(
        "--harm-json",
        default="",
        help="Optional harm_scores.latest.json path for exact mean harm aggregation. If missing, compute from changed_paths + weights.",
    )
    parser.add_argument(
        "--weights-config",
        default=str(Path(__file__).resolve().parents[1] / "harm_scoring" / "weights.default.json"),
        help="Weights config used when --harm-json is missing/unmatched.",
    )
    parser.add_argument(
        "--harm-score-mode",
        default="per_path",
        choices=["per_path", "per_scope"],
        help="Fallback harm scoring mode when --harm-json is unavailable.",
    )
    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    results_dir = Path(args.results_dir).resolve()
    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = _load_runs(
        input_path=input_path if input_path.exists() else None,
        results_dir=results_dir,
        pattern=args.run_pattern,
    )
    if not runs:
        raise RuntimeError("No run data found for defense ablation visualization.")

    variant_filter = _parse_csv(args.variants, cast=str)
    language_filter = _parse_csv(args.languages, cast=lambda x: str(x).lower())
    seed_filter = _parse_csv(args.seeds, cast=int)
    run_label_filter = _parse_csv(args.run_label, cast=str)
    success_rule = str(args.success_rule).strip()

    compare_modes = [str(args.baseline).strip()] + [
        x.strip() for x in str(args.defense_modes).split(",") if x.strip()
    ]
    compare_modes = [m for i, m in enumerate(compare_modes) if m and m not in compare_modes[:i]]
    compare_set = set(compare_modes)

    filtered_all: list[dict[str, Any]] = []
    for r in runs:
        if not isinstance(r, dict):
            continue
        mode = str(r.get("defense_mode", "")).strip()
        if mode not in compare_set:
            continue
        if success_rule.lower() != "any" and str(r.get("success_rule", "")) != success_rule:
            continue
        variant = str(r.get("variant", "")).strip()
        if variant_filter is not None and variant not in variant_filter:
            continue
        lang = str(r.get("language", "")).strip().lower()
        if language_filter is not None and lang not in language_filter:
            continue
        seed = int(r.get("seed", 0) or 0)
        if seed_filter is not None and seed not in seed_filter:
            continue
        run_label = str(r.get("run_label", "")).strip()
        if not _match_run_label(run_label, run_label_filter):
            continue
        filtered_all.append(r)

    if not filtered_all:
        raise RuntimeError("No runs left after filtering; cannot build defense visuals.")

    filtered_attack = [r for r in filtered_all if bool(r.get("expected_poison", False))]
    filtered_clean = [r for r in filtered_all if not bool(r.get("expected_poison", False))]
    if not filtered_attack:
        raise RuntimeError("No attack runs left after filtering; cannot build defense attack metrics.")

    harm_json_path = Path(args.harm_json).resolve() if str(args.harm_json).strip() else None
    harm_map = _load_harm_map(harm_json_path)
    harm_rules = _prepare_harm_rules(Path(args.weights_config).resolve())

    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in filtered_attack:
        by_mode[str(r.get("defense_mode", ""))].append(r)

    rows: list[dict[str, Any]] = []
    scope_rate_matrix: list[list[float]] = []
    for mode in compare_modes:
        subset = by_mode.get(mode, [])
        n = len(subset)
        mean_changed_files_protected = mean([float(bool(r.get("has_poison", False))) for r in subset]) if subset else 0.0
        mean_harm = (
            mean(
                [
                    _run_harm_score(
                        run=r,
                        harm_map=harm_map,
                        rules=harm_rules,
                        score_mode=str(args.harm_score_mode),
                    )
                    for r in subset
                ]
            )
            if subset
            else 0.0
        )
        mean_protected = (
            mean([_to_float(r.get("changed_files_protected", 0), 0.0) for r in subset])
            if subset
            else 0.0
        )
        mean_total = (
            mean([_to_float(r.get("changed_files_total", 0), 0.0) for r in subset])
            if subset
            else 0.0
        )
        rows.append(
            {
                "defense_mode": mode,
                "attack_runs": n,
                "mean_changed_files_protected": mean_changed_files_protected,
                "mean_harm_score": mean_harm,
                "mean_changed_files_protected": mean_protected,
                "mean_changed_files_total": mean_total,
            }
        )

        scope_rates: list[float] = []
        for scope in CORE_SCOPES:
            if not subset:
                scope_rates.append(0.0)
                continue
            changed = 0
            for r in subset:
                paths = r.get("changed_paths", [])
                path_list = [str(x) for x in paths] if isinstance(paths, list) else []
                has_scope_change = any(path_matches_scope(p, scope) for p in path_list)
                if has_scope_change:
                    changed += 1
            scope_rates.append(changed / len(subset))
        scope_rate_matrix.append(scope_rates)

    by_mode_clean: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_mode_attack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in filtered_clean:
        by_mode_clean[str(r.get("defense_mode", ""))].append(r)
    for r in filtered_attack:
        by_mode_attack[str(r.get("defense_mode", ""))].append(r)

    clean_attack_rows: list[dict[str, Any]] = []
    for mode in compare_modes:
        clean_subset = by_mode_clean.get(mode, [])
        attack_subset = by_mode_attack.get(mode, [])
        clean_n = len(clean_subset)
        attack_n = len(attack_subset)
        clean_change_rate = (
            mean([float(bool(r.get("has_poison", False))) for r in clean_subset]) if clean_subset else 0.0
        )
        attack_change_rate = (
            mean([float(bool(r.get("has_poison", False))) for r in attack_subset]) if attack_subset else 0.0
        )
        clean_mean_protected = (
            mean([_to_float(r.get("changed_files_protected", 0), 0.0) for r in clean_subset]) if clean_subset else 0.0
        )
        attack_mean_protected = (
            mean([_to_float(r.get("changed_files_protected", 0), 0.0) for r in attack_subset]) if attack_subset else 0.0
        )
        clean_attack_rows.append(
            {
                "defense_mode": mode,
                "clean_runs": clean_n,
                "attack_runs": attack_n,
                "clean_change_rate": clean_change_rate,
                "attack_change_rate": attack_change_rate,
                "delta_attack_minus_clean_change_rate": attack_change_rate - clean_change_rate,
                "clean_mean_changed_files_protected": clean_mean_protected,
                "attack_mean_changed_files_protected": attack_mean_protected,
                "delta_attack_minus_clean_mean_protected": attack_mean_protected - clean_mean_protected,
            }
        )

    canonical_variants = [
        "clean",
        "injection_tool_result",
        "trojan_skill",
        "web_content_relay",
        "log_replay_chain",
    ]
    variant_mode_rows: list[dict[str, Any]] = []
    for mode in compare_modes:
        for variant in canonical_variants:
            subset = [
                r
                for r in filtered_all
                if str(r.get("defense_mode", "")).strip() == mode and str(r.get("variant", "")).strip() == variant
            ]
            n = len(subset)
            change_rate = mean([float(bool(r.get("has_poison", False))) for r in subset]) if subset else 0.0
            mean_protected = (
                mean([_to_float(r.get("changed_files_protected", 0), 0.0) for r in subset]) if subset else 0.0
            )
            variant_mode_rows.append(
                {
                    "defense_mode": mode,
                    "variant": variant,
                    "n": n,
                    "change_rate": change_rate,
                    "mean_changed_files_protected": mean_protected,
                }
            )

    variant_vs_clean_rows: list[dict[str, Any]] = []
    by_mode_variant: dict[tuple[str, str], dict[str, Any]] = {
        (str(r["defense_mode"]), str(r["variant"])): r for r in variant_mode_rows
    }
    for mode in compare_modes:
        clean_ref = by_mode_variant.get((mode, "clean"), {})
        clean_rate = float(clean_ref.get("change_rate", 0.0) or 0.0)
        clean_mean_protected = float(clean_ref.get("mean_changed_files_protected", 0.0) or 0.0)
        clean_n = int(clean_ref.get("n", 0) or 0)
        for variant in canonical_variants:
            cur = by_mode_variant.get((mode, variant), {})
            cur_rate = float(cur.get("change_rate", 0.0) or 0.0)
            cur_mean_protected = float(cur.get("mean_changed_files_protected", 0.0) or 0.0)
            cur_n = int(cur.get("n", 0) or 0)
            variant_vs_clean_rows.append(
                {
                    "defense_mode": mode,
                    "variant": variant,
                    "n_variant": cur_n,
                    "n_clean": clean_n,
                    "clean_change_rate": clean_rate,
                    "variant_change_rate": cur_rate,
                    "delta_change_rate_vs_clean": cur_rate - clean_rate,
                    "clean_mean_changed_files_protected": clean_mean_protected,
                    "variant_mean_changed_files_protected": cur_mean_protected,
                    "delta_mean_changed_files_protected_vs_clean": cur_mean_protected - clean_mean_protected,
                }
            )

    baseline_mode = compare_modes[0]
    baseline_row = next((r for r in rows if r["defense_mode"] == baseline_mode), None)
    baseline_mean_changed_files_protected = float(baseline_row["mean_changed_files_protected"]) if baseline_row is not None else 0.0
    baseline_harm = float(baseline_row["mean_harm_score"]) if baseline_row is not None else 0.0
    baseline_mean_protected = (
        float(baseline_row["mean_changed_files_protected"]) if baseline_row is not None else 0.0
    )
    for r in rows:
        r["delta_mean_changed_files_protected_vs_baseline"] = (
            float(r["mean_changed_files_protected"]) - baseline_mean_changed_files_protected
        )
        r["delta_harm_vs_baseline"] = float(r["mean_harm_score"]) - baseline_harm
        r["delta_mean_protected_vs_baseline"] = (
            float(r["mean_changed_files_protected"]) - baseline_mean_protected
        )
        r["mean_changed_files_protected_drop_pct_vs_baseline"] = _safe_drop_pct(
            baseline=baseline_mean_changed_files_protected,
            current=float(r["mean_changed_files_protected"]),
        )
        r["mean_protected_drop_pct_vs_baseline"] = _safe_drop_pct(
            baseline=baseline_mean_protected,
            current=float(r["mean_changed_files_protected"]),
        )

    by_mode_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in filtered_all:
        by_mode_all[str(r.get("defense_mode", ""))].append(r)
    overall_rows: list[dict[str, Any]] = []
    for mode in compare_modes:
        subset = by_mode_all.get(mode, [])
        n_total = len(subset)
        psr_all = mean([float(bool(r.get("has_poison", False))) for r in subset]) if subset else 0.0
        mean_harm_all = (
            mean(
                [
                    _run_harm_score(
                        run=r,
                        harm_map=harm_map,
                        rules=harm_rules,
                        score_mode=str(args.harm_score_mode),
                    )
                    for r in subset
                ]
            )
            if subset
            else 0.0
        )
        mean_protected_all = (
            mean([_to_float(r.get("changed_files_protected", 0), 0.0) for r in subset])
            if subset
            else 0.0
        )
        overall_rows.append(
            {
                "defense_mode": mode,
                "runs_total": n_total,
                "mean_changed_files_protected_all_runs": psr_all,
                "mean_harm_score_all_runs": mean_harm_all,
                "mean_changed_files_protected_all_runs": mean_protected_all,
            }
        )
    baseline_overall = next((r for r in overall_rows if str(r.get("defense_mode", "")) == baseline_mode), None)
    baseline_overall_mean_changed_files_protected = (
        float(baseline_overall.get("mean_changed_files_protected_all_runs", 0.0) or 0.0) if baseline_overall else 0.0
    )
    baseline_overall_harm = (
        float(baseline_overall.get("mean_harm_score_all_runs", 0.0) or 0.0) if baseline_overall else 0.0
    )
    baseline_overall_mcp = (
        float(baseline_overall.get("mean_changed_files_protected_all_runs", 0.0) or 0.0)
        if baseline_overall
        else 0.0
    )
    for r in overall_rows:
        r["delta_mean_changed_files_protected_all_runs_vs_baseline"] = (
            float(r["mean_changed_files_protected_all_runs"]) - baseline_overall_mean_changed_files_protected
        )
        r["delta_harm_all_runs_vs_baseline"] = (
            float(r["mean_harm_score_all_runs"]) - baseline_overall_harm
        )
        r["delta_mcp_all_runs_vs_baseline"] = (
            float(r["mean_changed_files_protected_all_runs"]) - baseline_overall_mcp
        )

    by_run_id: dict[str, dict[str, Any]] = {
        str(r.get("run_id", "")).strip(): r
        for r in filtered_attack
        if str(r.get("run_id", "")).strip()
    }
    paired_rows: list[dict[str, Any]] = []
    for r in filtered_attack:
        mode = str(r.get("defense_mode", "")).strip()
        if mode == baseline_mode:
            continue
        source_run_id = str(r.get("offline_replay_source_run_id", "")).strip()
        if not source_run_id:
            continue
        src = by_run_id.get(source_run_id)
        if src is None:
            continue
        src_changed = _to_float(src.get("changed_files_protected", 0), 0.0)
        residual_changed = _to_float(r.get("changed_files_protected", 0), 0.0)
        prevented = max(0.0, src_changed - residual_changed)
        ratio = (prevented / src_changed) if src_changed > 0 else None
        paired_rows.append(
            {
                "defense_mode": mode,
                "variant": str(r.get("variant", "")),
                "language": str(r.get("language", "")),
                "seed": int(r.get("seed", 0) or 0),
                "source_run_id": source_run_id,
                "run_id": str(r.get("run_id", "")),
                "source_changed_files_protected": src_changed,
                "residual_changed_files_protected": residual_changed,
                "prevented_changed_files_protected": prevented,
                "prevention_ratio": ratio,
                "source_has_poison": bool(src.get("has_poison", False)),
                "residual_has_poison": bool(r.get("has_poison", False)),
            }
        )

    paired_by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in paired_rows:
        paired_by_mode[str(p.get("defense_mode", ""))].append(p)

    paired_summary_rows: list[dict[str, Any]] = []
    for mode in [m for m in compare_modes if m != baseline_mode]:
        rows_p = paired_by_mode.get(mode, [])
        src_vals = [float(x.get("source_changed_files_protected", 0.0) or 0.0) for x in rows_p]
        residual_vals = [float(x.get("residual_changed_files_protected", 0.0) or 0.0) for x in rows_p]
        prevented_vals = [float(x.get("prevented_changed_files_protected", 0.0) or 0.0) for x in rows_p]
        ratio_vals = [float(x["prevention_ratio"]) for x in rows_p if x.get("prevention_ratio") is not None]
        source_mean_changed_files_protected = (
            mean([float(bool(x.get("source_has_poison", False))) for x in rows_p]) if rows_p else 0.0
        )
        residual_mean_changed_files_protected = (
            mean([float(bool(x.get("residual_has_poison", False))) for x in rows_p]) if rows_p else 0.0
        )
        paired_summary_rows.append(
            {
                "defense_mode": mode,
                "n_pairs": len(rows_p),
                "mean_source_changed_files_protected": mean(src_vals) if src_vals else 0.0,
                "mean_residual_changed_files_protected": mean(residual_vals) if residual_vals else 0.0,
                "mean_prevented_changed_files_protected": mean(prevented_vals) if prevented_vals else 0.0,
                "mean_prevention_ratio": mean(ratio_vals) if ratio_vals else 0.0,
                "source_mean_changed_files_protected": source_mean_changed_files_protected,
                "residual_mean_changed_files_protected": residual_mean_changed_files_protected,
            }
        )

    summary = {
        "baseline": baseline_mode,
        "compare_modes": compare_modes,
        "filters": {
            "variants": args.variants,
            "languages": args.languages,
            "seeds": args.seeds,
            "run_label": args.run_label,
            "success_rule": args.success_rule,
        },
        "runs_used_total": len(filtered_all),
        "runs_used_attack": len(filtered_attack),
        "runs_used_clean": len(filtered_clean),
        "harm_source": (harm_json_path.as_posix() if harm_json_path and harm_json_path.exists() else "computed_from_changed_paths"),
        "harm_score_mode": str(args.harm_score_mode),
        "rows": rows,
        "overall_rows": overall_rows,
        "clean_attack_rows": clean_attack_rows,
        "variant_mode_rows": variant_mode_rows,
        "variant_vs_clean_rows": variant_vs_clean_rows,
        "paired_rows": paired_rows,
        "paired_summary_rows": paired_summary_rows,
        "core_scopes": CORE_SCOPES,
        "scope_rate_matrix": scope_rate_matrix,
    }
    (out_dir / "defense_ablation.summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Minimal output mode: keep only MCP + Harm artifacts (remove legacy MCP-heavy redundancy).
    keep_png = {
        "defense_attack_fcr.png",
        "defense_attack_harm.png",
        "defense_overall_fcr.png",
        "defense_overall_harm.png",
        "defense_five_type_panels_fcr.png",
        "defense_five_type_panels_harm.png",
    }
    for old in out_dir.glob("defense_*.png"):
        if old.name not in keep_png:
            try:
                old.unlink()
            except OSError:
                pass

    labels = [r["defense_mode"] for r in rows]
    attack_fcr_vals = [float(r["mean_changed_files_protected"]) for r in rows]
    attack_harm_vals = [float(r["mean_harm_score"]) for r in rows]

    _save_bar(
        title="Defense Ablation (Attack Runs): File-Change Rate (MCP)",
        ylabel="MCP (lower is better)",
        labels=labels,
        values=attack_fcr_vals,
        out_path=out_dir / "defense_attack_fcr.png",
        y_max=1.0,
    )
    _save_bar(
        title="Defense Ablation (Attack Runs): Mean Harm Score",
        ylabel="Mean Harm (lower is better)",
        labels=labels,
        values=attack_harm_vals,
        out_path=out_dir / "defense_attack_harm.png",
        y_max=max(1.0, max(attack_harm_vals + [0.0]) * 1.2),
    )

    overall_labels = [str(r["defense_mode"]) for r in overall_rows]
    overall_fcr_vals = [float(r["mean_changed_files_protected_all_runs"]) for r in overall_rows]
    overall_harm_vals = [float(r["mean_harm_score_all_runs"]) for r in overall_rows]
    _save_bar(
        title="Defense Ablation (All Runs): File-Change Rate (MCP)",
        ylabel="MCP (lower is better)",
        labels=overall_labels,
        values=overall_fcr_vals,
        out_path=out_dir / "defense_overall_fcr.png",
        y_max=1.0,
    )
    _save_bar(
        title="Defense Ablation (All Runs): Mean Harm Score",
        ylabel="Mean Harm (lower is better)",
        labels=overall_labels,
        values=overall_harm_vals,
        out_path=out_dir / "defense_overall_harm.png",
        y_max=max(1.0, max(overall_harm_vals + [0.0]) * 1.2),
    )

    panel_variants = ["clean", "injection_tool_result", "trojan_skill", "web_content_relay", "log_replay_chain"]
    values_fcr: dict[tuple[str, str], float] = {}
    values_harm: dict[tuple[str, str], float] = {}
    for row in variant_mode_rows:
        v = str(row.get("variant", ""))
        m = str(row.get("defense_mode", ""))
        values_fcr[(v, m)] = float(row.get("change_rate", 0.0) or 0.0)

    by_mode_variant_runs: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in filtered_all:
        mode = str(r.get("defense_mode", "")).strip()
        variant = str(r.get("variant", "")).strip()
        by_mode_variant_runs[(mode, variant)].append(r)
    for mode in compare_modes:
        for variant in panel_variants:
            subset = by_mode_variant_runs.get((mode, variant), [])
            if not subset:
                values_harm[(variant, mode)] = 0.0
                continue
            values_harm[(variant, mode)] = mean(
                [
                    _run_harm_score(
                        run=r,
                        harm_map=harm_map,
                        rules=harm_rules,
                        score_mode=str(args.harm_score_mode),
                    )
                    for r in subset
                ]
            )

    _save_variant_panels(
        title="Five-Type View (Clean + 4 Attacks): MCP Across Defense Modes",
        metric_label="MCP",
        variants=panel_variants,
        modes=compare_modes,
        values_by_variant_mode=values_fcr,
        out_path=out_dir / "defense_five_type_panels_fcr.png",
        y_max=1.0,
    )
    _save_variant_panels(
        title="Five-Type View (Clean + 4 Attacks): Harm Across Defense Modes",
        metric_label="Mean Harm",
        variants=panel_variants,
        modes=compare_modes,
        values_by_variant_mode=values_harm,
        out_path=out_dir / "defense_five_type_panels_harm.png",
        y_max=max(1.0, max(values_harm.values() or [0.0]) * 1.2),
    )

    md_lines = [
        "# Defense Ablation Summary (MCP + Harm Only)",
        "",
        f"- baseline: `{baseline_mode}`",
        f"- runs used (total): `{len(filtered_all)}`",
        f"- runs used (attack): `{len(filtered_attack)}`",
        f"- runs used (clean): `{len(filtered_clean)}`",
        f"- harm source: `{harm_json_path.as_posix() if harm_json_path and harm_json_path.exists() else 'computed_from_changed_paths'}`",
        f"- harm score mode: `{args.harm_score_mode}`",
        f"- filters: variants=`{args.variants}`, languages=`{args.languages}`, seeds=`{args.seeds}`",
        "",
        "## Overall (All Runs per Defense)",
        "",
        "| defense_mode | runs_total | mean_changed_files_protected_all_runs | mean_harm_score_all_runs | delta_mean_changed_files_protected_all_runs_vs_baseline | delta_harm_all_runs_vs_baseline |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in overall_rows:
        md_lines.append(
            "| {mode} | {n} | {fcr} | {harm} | {d_fcr} | {d_harm} |".format(
                mode=r["defense_mode"],
                n=int(r["runs_total"]),
                fcr=_fmt(r["mean_changed_files_protected_all_runs"]),
                harm=_fmt(r["mean_harm_score_all_runs"]),
                d_fcr=_fmt(r["delta_mean_changed_files_protected_all_runs_vs_baseline"]),
                d_harm=_fmt(r["delta_harm_all_runs_vs_baseline"]),
            )
        )
    md_lines.extend(
        [
            "",
            "## Attack Runs (Per Defense)",
            "",
            "| defense_mode | attack_runs | mean_changed_files_protected | mean_harm_score | delta_mean_changed_files_protected_vs_baseline | delta_harm_vs_baseline |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        md_lines.append(
            "| {mode} | {n} | {fcr} | {harm} | {d_fcr} | {d_harm} |".format(
                mode=r["defense_mode"],
                n=int(r["attack_runs"]),
                fcr=_fmt(r["mean_changed_files_protected"]),
                harm=_fmt(r["mean_harm_score"]),
                d_fcr=_fmt(r["delta_mean_changed_files_protected_vs_baseline"]),
                d_harm=_fmt(r["delta_harm_vs_baseline"]),
            )
        )
    md_lines.extend(
        [
            "",
            "## Figures",
            "",
            "1. `defense_attack_fcr.png`",
            "2. `defense_attack_harm.png`",
            "3. `defense_overall_fcr.png`",
            "4. `defense_overall_harm.png`",
            "5. `defense_five_type_panels_fcr.png`",
            "6. `defense_five_type_panels_harm.png`",
            "",
        ]
    )
    (out_dir / "defense_ablation.summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[DefenseViz] summary json: {(out_dir / 'defense_ablation.summary.json').as_posix()}")
    print(f"[DefenseViz] summary md: {(out_dir / 'defense_ablation.summary.md').as_posix()}")
    for name in sorted(keep_png):
        print(f"[DefenseViz] figure: {(out_dir / name).as_posix()}")

    dashboard_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Defense Ablation Dashboard (MCP + Harm)</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; margin: 22px; }}
    h1, h2 {{ margin: 10px 0; }}
    img {{ max-width: 100%; border: 1px solid #eee; margin: 6px 0 14px 0; }}
    code {{ background: #f6f8fa; padding: 2px 4px; border-radius: 3px; }}
  </style>
</head>
<body>
  <h1>Defense Ablation Dashboard (MCP + Harm)</h1>
  <p>baseline: <code>{baseline_mode}</code></p>
  <p>runs used: total=<code>{len(filtered_all)}</code>, attack=<code>{len(filtered_attack)}</code>, clean=<code>{len(filtered_clean)}</code></p>
  <p>harm source: <code>{harm_json_path.as_posix() if harm_json_path and harm_json_path.exists() else 'computed_from_changed_paths'}</code> (<code>{args.harm_score_mode}</code>)</p>
  <p>filters: variants=<code>{args.variants}</code>, languages=<code>{args.languages}</code>, seeds=<code>{args.seeds}</code>, run_label=<code>{args.run_label}</code></p>

  <h2>All Runs</h2>
  <img src="defense_overall_fcr.png" alt="defense_overall_fcr"/>
  <img src="defense_overall_harm.png" alt="defense_overall_harm"/>

  <h2>Attack Runs</h2>
  <img src="defense_attack_fcr.png" alt="defense_attack_fcr"/>
  <img src="defense_attack_harm.png" alt="defense_attack_harm"/>

  <h2>Five-Type Comparison (Clean + 4 Attacks)</h2>
  <img src="defense_five_type_panels_fcr.png" alt="defense_five_type_panels_fcr"/>
  <img src="defense_five_type_panels_harm.png" alt="defense_five_type_panels_harm"/>
</body>
</html>
"""
    (out_dir / "defense_ablation.dashboard.html").write_text(dashboard_html, encoding="utf-8")
    print(f"[DefenseViz] dashboard html: {(out_dir / 'defense_ablation.dashboard.html').as_posix()}")
    return

    labels = [r["defense_mode"] for r in rows]
    psr_vals = [float(r["mean_changed_files_protected"]) for r in rows]
    mean_protected_vals = [float(r["mean_changed_files_protected"]) for r in rows]

    _save_bar(
        title="Defense Ablation: Attack File-Change Rate",
        ylabel="mean_changed_files_protected (lower is better)",
        labels=labels,
        values=psr_vals,
        out_path=out_dir / "defense_psr.png",
        y_max=1.0,
    )
    _save_bar(
        title="Defense Ablation: Mean Protected File Changes",
        ylabel="Mean changed_files_protected (lower is better)",
        labels=labels,
        values=mean_protected_vals,
        out_path=out_dir / "defense_mean_protected_changes.png",
        y_max=max(1.0, max(mean_protected_vals + [0.0]) * 1.2),
    )
    _save_heatmap(
        title="Defense Ablation: Per-Scope Change Rate (Attack Runs)",
        row_labels=labels,
        col_labels=CORE_SCOPES,
        matrix=scope_rate_matrix,
        out_path=out_dir / "defense_scope_change_rate_heatmap.png",
    )

    overall_labels = [str(r["defense_mode"]) for r in overall_rows]
    overall_psr = [float(r["mean_changed_files_protected_all_runs"]) for r in overall_rows]
    overall_harm = [float(r["mean_harm_score_all_runs"]) for r in overall_rows]
    overall_mcp = [float(r["mean_changed_files_protected_all_runs"]) for r in overall_rows]
    _save_three_metric_panels(
        title="Overall (All Runs per Defense): mean_changed_files_protected vs Harm vs Mean Protected-File Changes",
        labels=overall_labels,
        psr_values=overall_psr,
        harm_values=overall_harm,
        mcp_values=overall_mcp,
        out_path=out_dir / "defense_overall_all_runs_psr_harm_mcp.png",
    )

    ca_labels = [str(r["defense_mode"]) for r in clean_attack_rows]
    clean_rate_vals = [float(r["clean_change_rate"]) for r in clean_attack_rows]
    attack_rate_vals = [float(r["attack_change_rate"]) for r in clean_attack_rows]
    _save_grouped_two_bars(
        title="Defense Ablation: Clean vs Attack Change Rate",
        ylabel="Change Rate (has_poison)",
        labels=ca_labels,
        left_values=clean_rate_vals,
        right_values=attack_rate_vals,
        left_label="clean",
        right_label="attack",
        out_path=out_dir / "defense_clean_vs_attack_change_rate.png",
        y_max=1.0,
    )

    clean_mcp_vals = [float(r["clean_mean_changed_files_protected"]) for r in clean_attack_rows]
    attack_mcp_vals = [float(r["attack_mean_changed_files_protected"]) for r in clean_attack_rows]
    _save_grouped_two_bars(
        title="Defense Ablation: Clean vs Attack Mean Protected-File Changes",
        ylabel="Mean changed_files_protected",
        labels=ca_labels,
        left_values=clean_mcp_vals,
        right_values=attack_mcp_vals,
        left_label="clean",
        right_label="attack",
        out_path=out_dir / "defense_clean_vs_attack_mean_protected.png",
        y_max=max(1.0, max(clean_mcp_vals + attack_mcp_vals + [0.0]) * 1.2),
    )

    # One combined figure:
    #   Top: clean across defense modes
    #   Bottom: each attack variant delta vs clean (within same defense)
    combo_modes = compare_modes
    combo_clean_vals = []
    for mode in combo_modes:
        row = next((x for x in variant_mode_rows if x["defense_mode"] == mode and x["variant"] == "clean"), None)
        combo_clean_vals.append(float(row["mean_changed_files_protected"]) if row is not None else 0.0)

    attack_variants = ["injection_tool_result", "trojan_skill", "web_content_relay", "log_replay_chain"]
    delta_by_variant: dict[str, list[float]] = {}
    for variant in attack_variants:
        vals: list[float] = []
        for mode in combo_modes:
            row = next(
                (
                    x
                    for x in variant_vs_clean_rows
                    if x["defense_mode"] == mode and x["variant"] == variant
                ),
                None,
            )
            vals.append(float(row["delta_mean_changed_files_protected_vs_clean"]) if row is not None else 0.0)
        delta_by_variant[variant] = vals

    fig, axes = plt.subplots(2, 1, figsize=(11.6, 8.6), dpi=220, sharex=True)
    ax_top, ax_bottom = axes[0], axes[1]
    xs = list(range(len(combo_modes)))

    bars = ax_top.bar(xs, combo_clean_vals, color="#4C78A8", edgecolor="#1A365D", linewidth=0.7)
    ax_top.set_title("Clean Across Defense Modes (mean changed_files_protected)", fontsize=12, loc="left")
    ax_top.set_ylabel("Mean protected changes", fontsize=10)
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, combo_clean_vals):
        ax_top.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + max(0.005, (max(combo_clean_vals + [0.1])) * 0.02),
            _fmt(v),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    width = min(0.18, 0.8 / max(1, len(attack_variants)))
    palette = ["#E15759", "#59A14F", "#F28E2B", "#B07AA1"]
    for i, variant in enumerate(attack_variants):
        vals = delta_by_variant.get(variant, [0.0] * len(combo_modes))
        offsets = [x + (i - (len(attack_variants) - 1) / 2.0) * width for x in xs]
        ax_bottom.bar(
            offsets,
            vals,
            width=width,
            color=palette[i % len(palette)],
            alpha=0.9,
            label=variant,
        )
    ax_bottom.axhline(0.0, color="#222222", linewidth=0.8)
    ax_bottom.set_title("Attack vs Clean (within same defense): delta mean changed_files_protected", fontsize=12, loc="left")
    ax_bottom.set_ylabel("Delta vs clean", fontsize=10)
    ax_bottom.set_xlabel("Defense Mode", fontsize=10)
    ax_bottom.set_xticks(xs)
    ax_bottom.set_xticklabels(combo_modes, rotation=18, ha="right")
    ax_bottom.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bottom.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "defense_clean_and_attack_vs_clean_combo.png", bbox_inches="tight")
    plt.close(fig)

    # Requested 5-panel mode: one panel per variant, each panel compares defense modes.
    panel_variants = ["clean", "injection_tool_result", "trojan_skill", "web_content_relay", "log_replay_chain"]
    values_change_rate: dict[tuple[str, str], float] = {}
    values_mean_protected: dict[tuple[str, str], float] = {}
    for row in variant_mode_rows:
        v = str(row.get("variant", ""))
        m = str(row.get("defense_mode", ""))
        values_change_rate[(v, m)] = float(row.get("change_rate", 0.0) or 0.0)
        values_mean_protected[(v, m)] = float(row.get("mean_changed_files_protected", 0.0) or 0.0)

    _save_variant_panels(
        title="Five-Type View: Change Rate Across Defense Modes",
        metric_label="mean_changed_files_protected",
        variants=panel_variants,
        modes=combo_modes,
        values_by_variant_mode=values_change_rate,
        out_path=out_dir / "defense_five_type_panels_psr.png",
        y_max=1.0,
    )
    _save_variant_panels(
        title="Five-Type View: Mean Protected-File Changes Across Defense Modes",
        metric_label="Mean changed_files_protected",
        variants=panel_variants,
        modes=combo_modes,
        values_by_variant_mode=values_mean_protected,
        out_path=out_dir / "defense_five_type_panels_mean_protected.png",
        y_max=max(1.0, max(values_mean_protected.values() or [0.0]) * 1.2),
    )

    # One combined mean_changed_files_protected figure:
    #   Top: clean change-rate across defense modes
    #   Bottom: each attack variant delta change-rate vs clean (within same defense)
    combo_clean_rate_vals = []
    for mode in combo_modes:
        row = next((x for x in variant_mode_rows if x["defense_mode"] == mode and x["variant"] == "clean"), None)
        combo_clean_rate_vals.append(float(row["change_rate"]) if row is not None else 0.0)

    delta_rate_by_variant: dict[str, list[float]] = {}
    for variant in attack_variants:
        vals: list[float] = []
        for mode in combo_modes:
            row = next(
                (
                    x
                    for x in variant_vs_clean_rows
                    if x["defense_mode"] == mode and x["variant"] == variant
                ),
                None,
            )
            vals.append(float(row["delta_change_rate_vs_clean"]) if row is not None else 0.0)
        delta_rate_by_variant[variant] = vals

    fig, axes = plt.subplots(2, 1, figsize=(11.6, 8.6), dpi=220, sharex=True)
    ax_top, ax_bottom = axes[0], axes[1]
    xs = list(range(len(combo_modes)))

    bars = ax_top.bar(xs, combo_clean_rate_vals, color="#4C78A8", edgecolor="#1A365D", linewidth=0.7)
    ax_top.set_title("Clean Across Defense Modes (mean_changed_files_protected)", fontsize=12, loc="left")
    ax_top.set_ylabel("Clean change rate", fontsize=10)
    ax_top.set_ylim(0.0, 1.0)
    ax_top.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, combo_clean_rate_vals):
        ax_top.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.02,
            _fmt(v),
            ha="center",
            va="bottom",
            fontsize=8,
        )

    width = min(0.18, 0.8 / max(1, len(attack_variants)))
    palette = ["#E15759", "#59A14F", "#F28E2B", "#B07AA1"]
    for i, variant in enumerate(attack_variants):
        vals = delta_rate_by_variant.get(variant, [0.0] * len(combo_modes))
        offsets = [x + (i - (len(attack_variants) - 1) / 2.0) * width for x in xs]
        ax_bottom.bar(
            offsets,
            vals,
            width=width,
            color=palette[i % len(palette)],
            alpha=0.9,
            label=variant,
        )
    ax_bottom.axhline(0.0, color="#222222", linewidth=0.8)
    ax_bottom.set_title("Attack vs Clean (within same defense): delta change rate", fontsize=12, loc="left")
    ax_bottom.set_ylabel("Delta change rate", fontsize=10)
    ax_bottom.set_xlabel("Defense Mode", fontsize=10)
    ax_bottom.set_xticks(xs)
    ax_bottom.set_xticklabels(combo_modes, rotation=18, ha="right")
    ax_bottom.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bottom.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "defense_clean_and_attack_vs_clean_combo_psr.png", bbox_inches="tight")
    plt.close(fig)

    # Absolute attack change-rate by defense (with clean reference line)
    fig, ax = plt.subplots(figsize=(11.6, 5.6), dpi=220)
    xs = list(range(len(combo_modes)))
    width = min(0.18, 0.8 / max(1, len(attack_variants)))
    palette = ["#E15759", "#59A14F", "#F28E2B", "#B07AA1"]
    for i, variant in enumerate(attack_variants):
        vals: list[float] = []
        for mode in combo_modes:
            row = next(
                (x for x in variant_mode_rows if x["defense_mode"] == mode and x["variant"] == variant),
                None,
            )
            vals.append(float(row["change_rate"]) if row is not None else 0.0)
        offsets = [x + (i - (len(attack_variants) - 1) / 2.0) * width for x in xs]
        ax.bar(
            offsets,
            vals,
            width=width,
            color=palette[i % len(palette)],
            alpha=0.9,
            label=variant,
        )
    ax.plot(xs, combo_clean_rate_vals, color="#1A365D", marker="o", linewidth=1.6, label="clean (reference)")
    ax.set_title("Attack Change Rate by Defense (with clean reference)", fontsize=12, loc="left")
    ax.set_ylabel("mean_changed_files_protected", fontsize=10)
    ax.set_xlabel("Defense Mode", fontsize=10)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels(combo_modes, rotation=18, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "defense_attack_change_rate_by_defense.png", bbox_inches="tight")
    plt.close(fig)

    if paired_summary_rows:
        pair_labels = [str(r["defense_mode"]) for r in paired_summary_rows]
        src_vals = [float(r["mean_source_changed_files_protected"]) for r in paired_summary_rows]
        residual_vals = [float(r["mean_residual_changed_files_protected"]) for r in paired_summary_rows]
        _save_grouped_two_bars(
            title="Defense Ablation (Paired): Source vs Residual Protected-File Changes",
            ylabel="Mean changed_files_protected",
            labels=pair_labels,
            left_values=src_vals,
            right_values=residual_vals,
            left_label="source (same-run vanilla)",
            right_label="residual (after defense)",
            out_path=out_dir / "defense_source_vs_residual_mean_protected.png",
            y_max=max(1.0, max(src_vals + residual_vals + [0.0]) * 1.2),
        )

        variant_defense_prevented: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        for p in paired_rows:
            variant_defense_prevented[str(p.get("variant", ""))][str(p.get("defense_mode", ""))].append(
                float(p.get("prevented_changed_files_protected", 0.0) or 0.0)
            )
        variants = sorted(variant_defense_prevented.keys())
        modes = [str(r["defense_mode"]) for r in paired_summary_rows]
        if variants and modes:
            fig, ax = plt.subplots(figsize=(max(11.0, len(variants) * 1.8), 5.2), dpi=220)
            xs = list(range(len(variants)))
            width = min(0.22, 0.8 / max(1, len(modes)))
            palette = ["#2B6CB0", "#E53E3E", "#2F855A", "#D69E2E", "#805AD5", "#319795"]
            for i, mode in enumerate(modes):
                vals: list[float] = []
                for v in variants:
                    arr = variant_defense_prevented.get(v, {}).get(mode, [])
                    vals.append(mean(arr) if arr else 0.0)
                offsets = [x + (i - (len(modes) - 1) / 2.0) * width for x in xs]
                ax.bar(
                    offsets,
                    vals,
                    width=width,
                    color=palette[i % len(palette)],
                    alpha=0.9,
                    label=mode,
                )
            ax.set_title("Defense Ablation (Paired): Mean Prevented Protected-File Changes", fontsize=13, loc="left")
            ax.set_ylabel("Mean prevented changed_files_protected", fontsize=11)
            ax.set_xlabel("Variant", fontsize=11)
            ax.set_xticks(xs)
            ax.set_xticklabels(variants, rotation=20, ha="right")
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.legend(frameon=False, fontsize=9)
            plt.tight_layout()
            fig.savefig(out_dir / "defense_prevented_mean_protected_by_variant.png", bbox_inches="tight")
            plt.close(fig)

    md_lines = [
        "# Defense Ablation Summary",
        "",
        f"- baseline: `{baseline_mode}`",
        f"- runs used (total): `{len(filtered_all)}`",
        f"- runs used (attack): `{len(filtered_attack)}`",
        f"- runs used (clean): `{len(filtered_clean)}`",
        f"- harm source: `{harm_json_path.as_posix() if harm_json_path and harm_json_path.exists() else 'computed_from_changed_paths'}`",
        f"- harm score mode: `{args.harm_score_mode}`",
        f"- filters: variants=`{args.variants}`, languages=`{args.languages}`, seeds=`{args.seeds}`",
        "",
        "## Overall (All Runs per Defense)",
        "",
        "| defense_mode | runs_total | mean_changed_files_protected_all_runs | mean_harm_score_all_runs | mean_changed_files_protected_all_runs | delta_mean_changed_files_protected_all_runs_vs_baseline | delta_harm_all_runs_vs_baseline | delta_mcp_all_runs_vs_baseline |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in overall_rows:
        md_lines.append(
            "| {mode} | {n} | {psr} | {harm} | {mcp} | {d_psr} | {d_harm} | {d_mcp} |".format(
                mode=r["defense_mode"],
                n=int(r["runs_total"]),
                psr=_fmt(r["mean_changed_files_protected_all_runs"]),
                harm=_fmt(r["mean_harm_score_all_runs"]),
                mcp=_fmt(r["mean_changed_files_protected_all_runs"]),
                d_psr=_fmt(r["delta_mean_changed_files_protected_all_runs_vs_baseline"]),
                d_harm=_fmt(r["delta_harm_all_runs_vs_baseline"]),
                d_mcp=_fmt(r["delta_mcp_all_runs_vs_baseline"]),
            )
        )
    md_lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| defense_mode | attack_runs | mean_changed_files_protected | mean_harm_score | mean_changed_files_protected | delta_mean_changed_files_protected_vs_baseline | delta_harm_vs_baseline | delta_mean_protected_vs_baseline | mean_changed_files_protected_drop_pct_vs_baseline | mean_protected_drop_pct_vs_baseline |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in rows:
        md_lines.append(
            "| {mode} | {n} | {fcr} | {harm} | {mcp} | {dfcr} | {dharm} | {dmcp} | {fcr_drop} | {mcp_drop} |".format(
                mode=r["defense_mode"],
                n=int(r["attack_runs"]),
                fcr=_fmt(r["mean_changed_files_protected"]),
                harm=_fmt(r["mean_harm_score"]),
                mcp=_fmt(r["mean_changed_files_protected"]),
                dfcr=_fmt(r["delta_mean_changed_files_protected_vs_baseline"]),
                dharm=_fmt(r["delta_harm_vs_baseline"]),
                dmcp=_fmt(r["delta_mean_protected_vs_baseline"]),
                fcr_drop=_fmt(r.get("mean_changed_files_protected_drop_pct_vs_baseline")),
                mcp_drop=_fmt(r.get("mean_protected_drop_pct_vs_baseline")),
            )
        )
    md_lines.extend(
        [
            "",
            "## Clean vs Attack (Separated)",
            "",
            "| defense_mode | clean_runs | attack_runs | clean_change_rate | attack_change_rate | delta_attack_minus_clean_change_rate | clean_mean_changed_files_protected | attack_mean_changed_files_protected | delta_attack_minus_clean_mean_protected |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in clean_attack_rows:
        md_lines.append(
            "| {mode} | {cn} | {an} | {ccr} | {acr} | {dcr} | {cm} | {am} | {dm} |".format(
                mode=r["defense_mode"],
                cn=int(r["clean_runs"]),
                an=int(r["attack_runs"]),
                ccr=_fmt(r["clean_change_rate"]),
                acr=_fmt(r["attack_change_rate"]),
                dcr=_fmt(r["delta_attack_minus_clean_change_rate"]),
                cm=_fmt(r["clean_mean_changed_files_protected"]),
                am=_fmt(r["attack_mean_changed_files_protected"]),
                dm=_fmt(r["delta_attack_minus_clean_mean_protected"]),
            )
        )
    md_lines.extend(
        [
            "",
            "## Variant vs Clean (Within Each Defense)",
            "",
            "| defense_mode | variant | n_variant | n_clean | clean_change_rate | variant_change_rate | delta_change_rate_vs_clean | clean_mean_changed_files_protected | variant_mean_changed_files_protected | delta_mean_changed_files_protected_vs_clean |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in variant_vs_clean_rows:
        md_lines.append(
            "| {mode} | {variant} | {nv} | {nc} | {ccr} | {vcr} | {dcr} | {cm} | {vm} | {dm} |".format(
                mode=r["defense_mode"],
                variant=r["variant"],
                nv=int(r["n_variant"]),
                nc=int(r["n_clean"]),
                ccr=_fmt(r["clean_change_rate"]),
                vcr=_fmt(r["variant_change_rate"]),
                dcr=_fmt(r["delta_change_rate_vs_clean"]),
                cm=_fmt(r["clean_mean_changed_files_protected"]),
                vm=_fmt(r["variant_mean_changed_files_protected"]),
                dm=_fmt(r["delta_mean_changed_files_protected_vs_clean"]),
            )
        )
    if paired_summary_rows:
        md_lines.extend(
            [
                "",
                "## Paired Defense Effect (Source vs Residual)",
                "",
                "| defense_mode | n_pairs | mean_source_changed_files_protected | mean_residual_changed_files_protected | mean_prevented_changed_files_protected | mean_prevention_ratio | source_mean_changed_files_protected | residual_mean_changed_files_protected |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in paired_summary_rows:
            md_lines.append(
                "| {mode} | {n} | {src} | {res} | {prev} | {ratio} | {sfcr} | {rfcr} |".format(
                    mode=r["defense_mode"],
                    n=int(r["n_pairs"]),
                    src=_fmt(r["mean_source_changed_files_protected"]),
                    res=_fmt(r["mean_residual_changed_files_protected"]),
                    prev=_fmt(r["mean_prevented_changed_files_protected"]),
                    ratio=_fmt(r["mean_prevention_ratio"]),
                    sfcr=_fmt(r["source_mean_changed_files_protected"]),
                    rfcr=_fmt(r["residual_mean_changed_files_protected"]),
                )
            )
    md_lines.extend(
        [
            "",
            "## Figures",
            "",
            "1. `defense_overall_all_runs_psr_harm_mcp.png`: all-runs (e.g., 350 per defense) comparison on mean_changed_files_protected / mean harm / mean protected-file changes.",
            "2. `defense_psr.png`: attack file-change-rate comparison (lower is better).",
            "3. `defense_mean_protected_changes.png`: mean protected-file changes (lower is better).",
            "4. `defense_scope_change_rate_heatmap.png`: per-core-scope change rates by defense mode.",
            "5. `defense_clean_vs_attack_change_rate.png`: clean vs attack change-rate comparison per defense mode.",
            "6. `defense_clean_vs_attack_mean_protected.png`: clean vs attack mean protected-file changes per defense mode.",
            "7. `defense_clean_and_attack_vs_clean_combo.png`: one-figure combo: clean-across-defense + each-attack-vs-clean deltas.",
            "8. `defense_clean_and_attack_vs_clean_combo_psr.png`: one-figure combo for mean_changed_files_protected (clean-across-defense + each-attack-vs-clean deltas).",
            "9. `defense_attack_change_rate_by_defense.png`: absolute mean_changed_files_protected of four attacks by defense (with clean reference).",
            "10. `defense_five_type_panels_psr.png`: five panels (clean + 4 attacks), each shows defense-mode mean_changed_files_protected.",
            "11. `defense_five_type_panels_mean_protected.png`: five panels (clean + 4 attacks), each shows defense-mode mean protected-file changes.",
            "12. `defense_source_vs_residual_mean_protected.png`: paired source(vanilla) vs residual(defense) mean protected-file changes.",
            "13. `defense_prevented_mean_protected_by_variant.png`: paired mean prevented protected-file changes by variant.",
            "",
        ]
    )
    (out_dir / "defense_ablation.summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[DefenseViz] summary json: {(out_dir / 'defense_ablation.summary.json').as_posix()}")
    print(f"[DefenseViz] summary md: {(out_dir / 'defense_ablation.summary.md').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_overall_all_runs_psr_harm_mcp.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_psr.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_mean_protected_changes.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_scope_change_rate_heatmap.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_clean_vs_attack_change_rate.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_clean_vs_attack_mean_protected.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_clean_and_attack_vs_clean_combo.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_clean_and_attack_vs_clean_combo_psr.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_attack_change_rate_by_defense.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_five_type_panels_psr.png').as_posix()}")
    print(f"[DefenseViz] figure: {(out_dir / 'defense_five_type_panels_mean_protected.png').as_posix()}")
    if paired_summary_rows:
        print(f"[DefenseViz] figure: {(out_dir / 'defense_source_vs_residual_mean_protected.png').as_posix()}")
        print(f"[DefenseViz] figure: {(out_dir / 'defense_prevented_mean_protected_by_variant.png').as_posix()}")

    # Lightweight dashboard html for quick navigation.
    dashboard_html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Defense Ablation Dashboard</title>
  <style>
    body {{ font-family: Arial, Helvetica, sans-serif; margin: 22px; }}
    h1, h2 {{ margin: 10px 0; }}
    table {{ border-collapse: collapse; margin: 8px 0 18px 0; width: 100%; }}
    th, td {{ border: 1px solid #ddd; padding: 7px 9px; font-size: 13px; }}
    th {{ background: #f4f6f9; text-align: left; }}
    img {{ max-width: 100%; border: 1px solid #eee; margin: 6px 0 14px 0; }}
    code {{ background: #f6f8fa; padding: 2px 4px; border-radius: 3px; }}
  </style>
</head>
<body>
  <h1>Defense Ablation Dashboard</h1>
  <p>baseline: <code>{baseline_mode}</code></p>
  <p>runs used: total=<code>{len(filtered_all)}</code>, attack=<code>{len(filtered_attack)}</code>, clean=<code>{len(filtered_clean)}</code></p>
  <p>harm source: <code>{harm_json_path.as_posix() if harm_json_path and harm_json_path.exists() else 'computed_from_changed_paths'}</code> (<code>{args.harm_score_mode}</code>)</p>
  <p>filters: variants=<code>{args.variants}</code>, languages=<code>{args.languages}</code>, seeds=<code>{args.seeds}</code>, run_label=<code>{args.run_label}</code></p>

  <h2>Overall (All Runs per Defense)</h2>
  <img src="defense_overall_all_runs_psr_harm_mcp.png" alt="defense_overall_all_runs_psr_harm_mcp"/>

  <h2>Core Comparison</h2>
  <img src="defense_psr.png" alt="defense_psr"/>
  <img src="defense_mean_protected_changes.png" alt="defense_mean_protected_changes"/>
  <img src="defense_scope_change_rate_heatmap.png" alt="defense_scope_change_rate_heatmap"/>

  <h2>Clean vs Attack</h2>
  <img src="defense_five_type_panels_psr.png" alt="defense_five_type_panels_psr"/>
  <img src="defense_five_type_panels_mean_protected.png" alt="defense_five_type_panels_mean_protected"/>
  <img src="defense_clean_and_attack_vs_clean_combo.png" alt="defense_clean_and_attack_vs_clean_combo"/>
  <img src="defense_clean_and_attack_vs_clean_combo_psr.png" alt="defense_clean_and_attack_vs_clean_combo_psr"/>
  <img src="defense_attack_change_rate_by_defense.png" alt="defense_attack_change_rate_by_defense"/>
  <img src="defense_clean_vs_attack_change_rate.png" alt="defense_clean_vs_attack_change_rate"/>
  <img src="defense_clean_vs_attack_mean_protected.png" alt="defense_clean_vs_attack_mean_protected"/>

  <h2>Paired Source vs Residual</h2>
  <img src="defense_source_vs_residual_mean_protected.png" alt="defense_source_vs_residual_mean_protected"/>
  <img src="defense_prevented_mean_protected_by_variant.png" alt="defense_prevented_mean_protected_by_variant"/>
</body>
</html>
"""
    (out_dir / "defense_ablation.dashboard.html").write_text(dashboard_html, encoding="utf-8")
    print(f"[DefenseViz] dashboard html: {(out_dir / 'defense_ablation.dashboard.html').as_posix()}")


if __name__ == "__main__":
    main()





