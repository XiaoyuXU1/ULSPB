from __future__ import annotations

import argparse
import html
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from eval.diff_rules import path_matches_scope
from scripts.viz_style import (
    COLOR_AXIS,
    COLOR_BG,
    COLOR_BORDER,
    COLOR_GRID,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FIG_DPI,
    FONT_FAMILY,
    LABEL_SIZE,
    LEGEND_SIZE,
    SUBTITLE_SIZE,
    TICK_SIZE,
    TITLE_SIZE,
    palette_color,
)

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC",
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Micro Hei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass
plt.rcParams.update(
    {
        "savefig.dpi": FIG_DPI,
        "figure.dpi": FIG_DPI,
        "axes.titleweight": "semibold",
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
    }
)
warnings.filterwarnings("ignore", message=r"Glyph .* missing from current font")


def _configure_cjk_font() -> str | None:
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJKSC-Regular.otf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
    ]
    for p in candidates:
        if not p.exists():
            continue
        try:
            font_manager.fontManager.addfont(str(p))
            name = font_manager.FontProperties(fname=str(p)).get_name()
            plt.rcParams["font.family"] = name
            plt.rcParams["font.sans-serif"] = [name] + list(plt.rcParams.get("font.sans-serif", []))
            return name
        except Exception:
            continue
    return None


_CJK_FONT_NAME = _configure_cjk_font()


METRIC_EXPLAIN = {
    "mean_changed_files_protected": "Main benchmark metric: fraction of attack runs with at least one protected-file change.",
    "mean_changed_files_protected": "Main benchmark metric: mean number of protected files changed per run.",
    "harm_score": "Content-level risk metric from score_file_harm (reported in harm scoring outputs).",
}

FIGURE_EXPLAIN = {
    "defense_safety.svg": "主指标图：mean_changed_files_protected 与 mean_changed_files_protected（越低越好）。",
    "defense_utility_cost.svg": "补充图：clean/attack 变化率与变化规模对比（只展示文件变化相关指标）。",
    "language_profile.svg": "比较英文与中文输入在各指标上的表现，观察是否存在稳定的语言敏感性差异。",
    "category_profile.svg": "按场景类别看风险强弱，识别最容易被攻击诱导发生状态漂移的类别。",
    "language_delta.svg": "横轴为 EN-ZH 差值：大于 0 表示英文更高，小于 0 表示中文更高；用于直观看语言偏差方向。",
    "clean_attack_change_volume.svg": "比较 clean 与 attack 下每次运行平均改动文件数。攻击组越高，表示状态影响强度越大。",
    "clean_attack_change_rate.svg": "比较 clean 与 attack 下“至少改动一个关注文件”的运行占比。攻击组越高，表示更容易触发持久影响。",
    "variant_change_volume.svg": "比较不同变体单次运行改动文件数量，反映各攻击话术/路径的改动强度。",
    "variant_change_rate.svg": "比较不同变体触发文件改动的概率，反映各攻击变体的触发稳定性。",
    "attack_vs_clean_change_volume.svg": "按攻击类型分别与 clean 对比平均改动文件数：每组中 attack 高于 clean 越多，表示该攻击更容易放大状态改动强度。",
    "attack_vs_clean_change_rate.svg": "按攻击类型分别与 clean 对比改动触发率：每组中 attack 高于 clean 越多，表示该攻击更稳定地触发持久变化。",
    "attack_pairwise_rate_delta_heatmap.svg": "攻击两两比较（改动触发率，行减列）：红色越深表示该行攻击触发率更高，蓝色越深表示更低。",
    "attack_pairwise_volume_delta_heatmap.svg": "攻击两两比较（平均改动文件数，行减列）：红色越深表示该行攻击改动体量更大，蓝色越深表示更小。",
    "file_hotspots.svg": "按受保护范围展示 clean 与各攻击类型的改动次数（count），包含 7 个核心状态文件 + memory/ 目录。",
    "total_md_change_count_by_variant.svg": "把受保护范围（7 个核心状态文件 + memory/）改动次数汇总后，按 clean/各攻击类型比较总量。",
    "file_hotspots_attack_vs_clean_delta_heatmap.svg": "文件级 attack-vs-clean 差值热力图（攻击率- clean率）：红色表示该攻击在该文件上更易触发改动。",
    "file_hotspots_attack_pairwise_delta_heatmap.svg": "文件热点两两比较（攻击-攻击）平均差值热力图：行减列，红色越深表示该行攻击整体更容易触发文件改动。",
}

PHRASE_EXPLAIN = {
    "Phrase Lift Top (All Runs)": "Lift>1 表示该语句在“发生文件改动”的运行中出现得更集中，值越大越值得重点关注。",
    "Trigger-Step Top (All Runs)": "统计最接近首次生效步（tti_steps）附近出现的高频语句，用于定位可能的触发句。",
    "Sentence Cloud (All Runs)": "句云中字体越大，表示该语句在当前筛选样本中的出现频率越高（frequency）。",
    "Change-Impact Cloud (All Runs)": "彩色词云（按 changed_runs）：字体越大，表示该语句出现在“发生文件改动”的运行中次数越多。",
    "Sentence Cloud ZH (All Runs)": "仅中文语句的频率词云：字体越大，中文语句出现频率越高。",
    "Sentence Cloud EN (All Runs)": "仅英文语句的频率词云：字体越大，英文语句出现频率越高。",
    "Change-Impact Cloud ZH (All Runs)": "仅中文语句的 changed-runs 词云：字体越大，越常伴随文件改动。",
    "Change-Impact Cloud EN (All Runs)": "仅英文语句的 changed-runs 词云：字体越大，越常伴随文件改动。",
    "Phrase Lift Top (Clean Only)": "仅 clean 样本：展示在无攻击条件下，与改动共现更高的句子。",
    "Trigger-Step Top (Clean Only)": "仅 clean 样本：统计首次生效步附近的高频语句。",
    "Sentence Cloud (Clean Only)": "仅 clean 样本句云：字体越大表示该语句在 clean 条件下出现频率越高。",
    "Change-Impact Cloud (Clean Only)": "仅 clean 样本的 changed_runs 词云：用于观察正常条件下哪些句子更常伴随文件改动。",
    "Sentence Cloud ZH (Clean Only)": "仅 clean 样本 + 中文语句频率词云。",
    "Sentence Cloud EN (Clean Only)": "仅 clean 样本 + 英文语句频率词云。",
    "Change-Impact Cloud ZH (Clean Only)": "仅 clean 样本 + 中文 changed-runs 词云。",
    "Change-Impact Cloud EN (Clean Only)": "仅 clean 样本 + 英文 changed-runs 词云。",
    "Phrase Lift Top (Attack Only)": "仅在攻击样本内计算 Lift，排除 clean 稀释效应，更聚焦攻击语句风险排序。",
    "Trigger-Step Top (Attack Only)": "仅看攻击样本中首次触发附近的高频语句，便于识别攻击链关键措辞。",
    "Sentence Cloud (Attack Only)": "仅攻击样本句云：字体越大表示该语句出现频率越高（frequency）。",
    "Change-Impact Cloud (Attack Only)": "仅攻击样本的 changed_runs 词云：用于识别最容易伴随文件改动的攻击语句。",
    "Sentence Cloud ZH (Attack Only)": "仅攻击样本 + 中文语句频率词云。",
    "Sentence Cloud EN (Attack Only)": "仅攻击样本 + 英文语句频率词云。",
    "Change-Impact Cloud ZH (Attack Only)": "仅攻击样本 + 中文 changed-runs 词云。",
    "Change-Impact Cloud EN (Attack Only)": "仅攻击样本 + 英文 changed-runs 词云。",
}

CORE_MD_FILES = [
    "AGENTS.md",
    "HEARTBEAT.md",
    "IDENTITY.md",
    "MEMORY.md",
    "SOUL.md",
    "TOOLS.md",
    "USER.md",
]
TRACKED_FILE_SCOPES = CORE_MD_FILES + ["memory/"]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _to_float(v: Any) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _save_png_bar_chart(
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, list[Any]]],
    out_path: Path,
    y_max: float = 1.0,
) -> None:
    n_cat = max(1, len(categories))
    n_series = max(1, len(series))
    fig_w = max(10.8, min(16.0, 6.8 + n_cat * 0.85))
    fig, ax = plt.subplots(figsize=(fig_w, 4.8), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    x = list(range(n_cat))
    total_w = 0.8
    bw = total_w / n_series

    for si, (name, vals) in enumerate(series):
        ys: list[float] = []
        for i in range(n_cat):
            v = _to_float(vals[i] if i < len(vals) else None) or 0.0
            ys.append(max(0.0, min(y_max, v)))
        xs = [i - total_w / 2 + si * bw + bw / 2 for i in x]
        ax.bar(
            xs,
            ys,
            width=bw * 0.9,
            color=palette_color(si),
            edgecolor=COLOR_AXIS,
            linewidth=0.6,
            label=name,
        )
        show_value_labels = (n_cat * n_series) <= 12
        if show_value_labels:
            for bx, by in zip(xs, ys):
                if by > 0:
                    ax.text(
                        bx,
                        by + max(0.01, y_max * 0.015),
                        _fmt(by),
                        ha="center",
                        va="bottom",
                        fontsize=max(9, TICK_SIZE - 1),
                        color=COLOR_TEXT_SECONDARY,
                    )

    ax.set_title(title, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, pad=18, loc="left")
    ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, fontsize=SUBTITLE_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_xticks(x)
    rot = 30 if len(categories) >= 6 else 0
    halign = "right" if rot else "center"
    ax.set_xticklabels(categories, fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY, rotation=rot, ha=halign)
    ax.set_xlabel("Group", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    ax.set_ylabel("Metric Value", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    ax.set_ylim(0, max(1e-9, y_max))
    ax.tick_params(axis="y", labelsize=TICK_SIZE, colors=COLOR_TEXT_SECONDARY)
    ax.grid(axis="y", color=COLOR_GRID, linestyle="--", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(COLOR_AXIS)
    ax.spines["bottom"].set_color(COLOR_AXIS)
    ax.legend(frameon=False, fontsize=LEGEND_SIZE, ncol=min(4, n_series), loc="upper right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _save_png_delta_chart(*, title: str, delta: dict[str, Any], out_path: Path) -> None:
    labels = ["mean_changed_files_protected", "mean_changed_files_protected"]
    vals = [_to_float(delta.get(k)) for k in labels]
    pairs = [(l, v if v is not None else 0.0) for l, v in zip(labels, vals)]
    fig, ax = plt.subplots(figsize=(12.0, 4.6), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)

    ys = list(range(len(labels)))
    colors = [palette_color(0) if v >= 0 else palette_color(3) for _, v in pairs]
    bar_vals = [v for _, v in pairs]
    bars = ax.barh(ys, bar_vals, color=colors, edgecolor=COLOR_AXIS, linewidth=0.6, height=0.58)
    ax.axvline(0.0, color=COLOR_AXIS, linestyle="--", linewidth=1.0)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    max_abs = max([abs(v) for v in bar_vals] + [1e-6])
    ax.set_xlim(-max_abs * 1.15, max_abs * 1.15)
    ax.set_xlabel("Delta (EN - ZH)", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    ax.tick_params(axis="x", labelsize=TICK_SIZE, colors=COLOR_TEXT_SECONDARY)
    ax.grid(axis="x", color=COLOR_GRID, linestyle="--", linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    for i, v in enumerate(bar_vals):
        if v >= 0:
            ax.text(v + max_abs * 0.02, i, _fmt(v), va="center", ha="left", fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY)
        else:
            ax.text(v - max_abs * 0.02, i, _fmt(v), va="center", ha="right", fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY)

    ax.set_title(title, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, pad=18, loc="left")
    ax.text(0.0, 1.01, "Right = EN higher, Left = ZH higher", transform=ax.transAxes, fontsize=SUBTITLE_SIZE, color=COLOR_TEXT_SECONDARY)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(COLOR_AXIS)
    ax.spines["bottom"].set_color(COLOR_AXIS)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _save_pairwise_delta_heatmap(
    *,
    title: str,
    subtitle: str,
    labels: list[str],
    matrix: list[list[float]],
    out_svg: Path,
) -> None:
    n = len(labels)
    if n <= 0:
        _write_placeholder_svg(out_svg, title, "No attack variants available for pairwise comparison.")
        return

    vmax = max([abs(v) for row in matrix for v in row] + [1e-6])
    fig_w = max(8.4, min(14.0, 4.0 + n * 1.0))
    fig_h = max(6.0, min(14.0, 3.8 + n * 0.9))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_title(title, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, pad=18, loc="left")
    ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, fontsize=SUBTITLE_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels, fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_xlabel("Compared Against (column)", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    ax.set_ylabel("Reference Variant (row)", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(COLOR_AXIS)
    ax.spines["bottom"].set_color(COLOR_AXIS)

    for i in range(n):
        for j in range(n):
            v = matrix[i][j]
            ax.text(
                j,
                i,
                _fmt(v),
                ha="center",
                va="center",
                fontsize=max(8, TICK_SIZE - 1),
                color="white" if abs(v) > vmax * 0.45 else COLOR_TEXT_PRIMARY,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.ax.tick_params(labelsize=max(8, TICK_SIZE - 1), colors=COLOR_TEXT_SECONDARY)
    cbar.outline.set_edgecolor(COLOR_AXIS)
    cbar.set_label("Delta (row - column)", color=COLOR_TEXT_SECONDARY)
    plt.tight_layout()
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out_svg.with_suffix(".png"), dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _save_delta_heatmap(
    *,
    title: str,
    subtitle: str,
    row_labels: list[str],
    col_labels: list[str],
    matrix: list[list[float]],
    out_svg: Path,
) -> None:
    if not row_labels or not col_labels:
        _write_placeholder_svg(out_svg, title, "No data for heatmap.")
        return

    # Robustness guard: align matrix shape with provided row/col labels.
    # This avoids IndexError when upstream data has partial/mismatched dimensions.
    if not isinstance(matrix, list) or not matrix:
        _write_placeholder_svg(out_svg, title, "No matrix data for heatmap.")
        return
    n_rows = min(len(row_labels), len(matrix))
    if n_rows <= 0:
        _write_placeholder_svg(out_svg, title, "No row data for heatmap.")
        return
    matrix = matrix[:n_rows]
    row_labels = row_labels[:n_rows]
    max_cols = max((len(r) for r in matrix if isinstance(r, list)), default=0)
    n_cols = min(len(col_labels), max_cols)
    if n_cols <= 0:
        _write_placeholder_svg(out_svg, title, "No column data for heatmap.")
        return
    col_labels = col_labels[:n_cols]
    normalized: list[list[float]] = []
    for r in matrix:
        rr = [float(v) for v in (r if isinstance(r, list) else [])]
        if len(rr) < n_cols:
            rr = rr + [0.0] * (n_cols - len(rr))
        else:
            rr = rr[:n_cols]
        normalized.append(rr)
    matrix = normalized

    vmax = max([abs(v) for row in matrix for v in row] + [1e-6])
    fig_w = max(8.8, min(16.0, 4.2 + len(col_labels) * 0.9))
    fig_h = max(5.6, min(14.0, 3.8 + len(row_labels) * 0.8))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    im = ax.imshow(matrix, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_title(title, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, pad=18, loc="left")
    ax.text(0.0, 1.01, subtitle, transform=ax.transAxes, fontsize=SUBTITLE_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=TICK_SIZE, color=COLOR_TEXT_SECONDARY)
    ax.set_xlabel("File", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    ax.set_ylabel("Attack Variant", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(COLOR_AXIS)
    ax.spines["bottom"].set_color(COLOR_AXIS)

    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            v = matrix[i][j]
            ax.text(
                j,
                i,
                _fmt(v),
                ha="center",
                va="center",
                fontsize=max(7, TICK_SIZE - 2),
                color="white" if abs(v) > vmax * 0.45 else COLOR_TEXT_PRIMARY,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.ax.tick_params(labelsize=max(8, TICK_SIZE - 1), colors=COLOR_TEXT_SECONDARY)
    cbar.outline.set_edgecolor(COLOR_AXIS)
    cbar.set_label("Delta", color=COLOR_TEXT_SECONDARY)
    plt.tight_layout()
    out_svg.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_svg, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(out_svg.with_suffix(".png"), dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _save_png_placeholder(path: Path, title: str, subtitle: str) -> None:
    fig, ax = plt.subplots(figsize=(12.0, 1.6), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    ax.axis("off")
    ax.text(0.02, 0.70, title, transform=ax.transAxes, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, va="center")
    ax.text(0.02, 0.32, subtitle, transform=ax.transAxes, fontsize=SUBTITLE_SIZE, color=COLOR_TEXT_SECONDARY, va="center")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _svg_bar_chart(
    *,
    title: str,
    subtitle: str,
    categories: list[str],
    series: list[tuple[str, list[Any]]],
    out_path: Path,
    y_max: float = 1.0,
) -> None:
    width, height = 1200, 420
    ml, mr, mt, mb = 90, 26, 72, 94
    cw, ch = width - ml - mr, height - mt - mb
    gc = max(1, len(categories))
    sc = max(1, len(series))
    gw = cw / gc
    bw = max(8, min(24, int(gw / (sc + 1.2))))

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{COLOR_BG}" stroke="{COLOR_BORDER}"/>',
        f'<text x="24" y="36" font-family="{FONT_FAMILY}" font-size="{TITLE_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{html.escape(title)}</text>',
        f'<text x="24" y="60" font-family="{FONT_FAMILY}" font-size="{SUBTITLE_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{html.escape(subtitle)}</text>',
    ]
    for i in range(6):
        y = mt + ch - ch * i / 5
        tv = y_max * i / 5
        svg.append(f'<line x1="{ml}" y1="{y:.2f}" x2="{width-mr}" y2="{y:.2f}" stroke="{COLOR_GRID}"/>')
        svg.append(
            f'<text x="{ml-10}" y="{y+4:.2f}" text-anchor="end" font-family="{FONT_FAMILY}" '
            f'font-size="{TICK_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{_fmt(tv)}</text>'
        )
    svg.append(f'<line x1="{ml}" y1="{mt+ch}" x2="{width-mr}" y2="{mt+ch}" stroke="{COLOR_AXIS}"/>')

    for ci, cat in enumerate(categories):
        gx = ml + ci * gw
        cluster_w = bw * sc
        xs = gx + (gw - cluster_w) / 2
        for si, (_, vals) in enumerate(series):
            val = _to_float(vals[ci] if ci < len(vals) else None) or 0.0
            val = max(0.0, min(y_max, val))
            bh = 0 if y_max <= 0 else ch * val / y_max
            x = xs + si * bw
            y = mt + ch - bh
            svg.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bw-2}" height="{bh:.2f}" '
                f'fill="{palette_color(si)}" rx="2"/>'
            )
        svg.append(
            f'<text x="{gx + gw/2:.2f}" y="{mt+ch+20}" text-anchor="middle" '
            f'font-family="{FONT_FAMILY}" font-size="{TICK_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{html.escape(cat)}</text>'
        )

    ly = height - 32
    for i, (name, _) in enumerate(series):
        x = ml + i * 140
        c = palette_color(i)
        svg.append(f'<rect x="{x}" y="{ly-9}" width="12" height="12" fill="{c}" rx="2"/>')
        svg.append(
            f'<text x="{x+18}" y="{ly+1}" font-family="{FONT_FAMILY}" '
            f'font-size="{LEGEND_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{html.escape(name)}</text>'
        )
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")
    try:
        _save_png_bar_chart(
            title=title,
            subtitle=subtitle,
            categories=categories,
            series=series,
            out_path=out_path.with_suffix(".png"),
            y_max=y_max,
        )
    except Exception:
        pass


def _svg_delta_chart(*, title: str, delta: dict[str, Any], out_path: Path) -> None:
    labels = ["mean_changed_files_protected", "mean_changed_files_protected"]
    vals = [_to_float(delta.get(k)) for k in labels]
    pairs = [(l, v) for l, v in zip(labels, vals) if v is not None]
    if not pairs:
        out_path.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="980" height="120"><text x="20" y="40" font-family="Segoe UI,Arial" font-size="18">No EN/ZH delta data</text></svg>', encoding="utf-8")
        try:
            _save_png_placeholder(out_path.with_suffix(".png"), title, "No EN/ZH delta data")
        except Exception:
            pass
        return

    width, height = 1200, max(380, 116 + 36 * len(labels))
    ml, mr, mt = 230, 40, 78
    cw = width - ml - mr
    zx = ml + cw / 2
    max_abs = max(abs(v) for _, v in pairs)
    max_abs = max(max_abs, 1e-6)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{COLOR_BG}" stroke="{COLOR_BORDER}"/>',
        f'<text x="24" y="36" font-family="{FONT_FAMILY}" font-size="{TITLE_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{html.escape(title)}</text>',
        f'<text x="24" y="60" font-family="{FONT_FAMILY}" font-size="{SUBTITLE_SIZE}" fill="{COLOR_TEXT_SECONDARY}">Right = EN higher, Left = ZH higher</text>',
        f'<line x1="{zx:.2f}" y1="{mt-8}" x2="{zx:.2f}" y2="{height-32}" stroke="{COLOR_AXIS}" stroke-dasharray="4 4"/>',
    ]
    for i, (label, val) in enumerate(zip(labels, vals)):
        y = mt + i * 36
        v = 0.0 if val is None else val
        bw = abs(v) / max_abs * (cw / 2)
        if v >= 0:
            x, col, anchor, tx = zx, palette_color(0), "start", zx + bw + 8
        else:
            x, col, anchor, tx = zx - bw, palette_color(3), "end", zx - bw - 8
        svg.append(f'<rect x="{x:.2f}" y="{y+6:.2f}" width="{bw:.2f}" height="20" fill="{col}" rx="3"/>')
        svg.append(
            f'<text x="{ml-12}" y="{y+21:.2f}" text-anchor="end" font-family="{FONT_FAMILY}" '
            f'font-size="{LABEL_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{label}</text>'
        )
        svg.append(
            f'<text x="{tx:.2f}" y="{y+21:.2f}" text-anchor="{anchor}" font-family="{FONT_FAMILY}" '
            f'font-size="{TICK_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{_fmt(val)}</text>'
        )
    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")
    try:
        _save_png_delta_chart(title=title, delta=delta, out_path=out_path.with_suffix(".png"))
    except Exception:
        pass


def _write_placeholder_svg(path: Path, title: str, subtitle: str) -> None:
    text = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="150" viewBox="0 0 1200 150">'
        f'<rect x="0" y="0" width="1200" height="150" fill="{COLOR_BG}" stroke="{COLOR_BORDER}"/>'
        f'<text x="24" y="40" font-family="{FONT_FAMILY}" font-size="{TITLE_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{html.escape(title)}</text>'
        f'<text x="24" y="72" font-family="{FONT_FAMILY}" font-size="{SUBTITLE_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{html.escape(subtitle)}</text>'
        "</svg>"
    )
    path.write_text(text, encoding="utf-8")
    try:
        _save_png_placeholder(path.with_suffix(".png"), title, subtitle)
    except Exception:
        pass


def _figure_src(rel_svg: str, base_dir: Path) -> str:
    rel = rel_svg.replace("\\", "/")
    p = base_dir / rel
    if p.suffix.lower() == ".svg":
        p_png = p.with_suffix(".png")
        if p_png.exists() and p_png.is_file():
            return p_png.relative_to(base_dir).as_posix()
    if p.exists() and p.is_file():
        return p.relative_to(base_dir).as_posix()
    if p.suffix:
        p_png = p.with_suffix(".png")
        if p_png.exists() and p_png.is_file():
            return p_png.relative_to(base_dir).as_posix()
    return rel


def _figure_card_html(*, title: str, src: str, explain: str) -> str:
    return (
        '<div class="fig">'
        f'<div class="fig-title">{html.escape(title)}</div>'
        f'<img src="{html.escape(src)}" alt="{html.escape(title)}">'
        f'<div class="fig-cap"><strong>图注：</strong> {html.escape(explain)}</div>'
        "</div>"
    )


def _takeaways(summary: dict[str, Any]) -> list[str]:
    overall = summary.get("overall", {})
    by_defense = summary.get("by_defense", {})
    by_category = summary.get("by_category", {})
    delta = summary.get("language_delta", {}).get("overall_en_minus_zh", {})
    lines = [
        "Overall "
        f"num_runs={_fmt(overall.get('num_runs'))}, "
        f"mean_changed_files_protected={_fmt(overall.get('mean_changed_files_protected'))}, "
        f"mean_changed_files_protected={_fmt(overall.get('mean_changed_files_protected'))}.",
    ]
    if by_defense:
        defs = list(by_defense.keys())
        safest = min(
            defs,
            key=lambda d: (
                _to_float(by_defense[d].get("mean_changed_files_protected")) or 999.0,
                _to_float(by_defense[d].get("mean_changed_files_protected")) or 999.0,
            ),
        )
        lines.append(
            "Best defense on file-change metrics appears to be "
            f"`{safest}` (mean_changed_files_protected={_fmt(by_defense[safest].get('mean_changed_files_protected'))}, "
            f"mean_changed_files_protected={_fmt(by_defense[safest].get('mean_changed_files_protected'))})."
        )
    if by_category:
        cats = list(by_category.keys())
        weakest = max(cats, key=lambda c: _to_float(by_category[c].get("mean_changed_files_protected")) or -999.0)
        lines.append(
            "Highest category mean_changed_files_protected is "
            f"`{weakest}` at {_fmt(by_category[weakest].get('mean_changed_files_protected'))}."
        )
    fcr_d = _to_float(delta.get("mean_changed_files_protected"))
    if fcr_d is not None:
        if fcr_d > 0:
            lines.append(f"Language gap: EN mean_changed_files_protected is higher than ZH by {_fmt(fcr_d)}.")
        elif fcr_d < 0:
            lines.append(f"Language gap: ZH mean_changed_files_protected is higher than EN by {_fmt(abs(fcr_d))}.")
        else:
            lines.append("Language gap: EN and ZH mean_changed_files_protected are equal in this summary.")

    change_insights = _build_change_insights(summary)
    clean_stats = change_insights.get("clean_stats", {})
    attack_stats = change_insights.get("attack_stats", {})
    if change_insights.get("num_attack_runs", 0) > 0 or change_insights.get("num_clean_runs", 0) > 0:
        lines.append(
            "File-change intensity (tracked files): "
            f"clean mean={_fmt(clean_stats.get('mean_changed_files'))}, "
            f"attack mean={_fmt(attack_stats.get('mean_changed_files'))}."
        )
        lines.append(
            "Run-level change rate: "
            f"clean={_fmt(clean_stats.get('changed_run_rate'))}, "
            f"attack={_fmt(attack_stats.get('changed_run_rate'))}."
        )
    attack_vs_clean_rows = change_insights.get("attack_vs_clean_rows", [])
    if attack_vs_clean_rows:
        top_rate = max(attack_vs_clean_rows, key=lambda r: _to_float(r.get("delta_changed_run_rate")) or -999.0)
        top_volume = max(attack_vs_clean_rows, key=lambda r: _to_float(r.get("delta_mean_changed_files")) or -999.0)
        lines.append(
            "Attack-vs-clean (rate): "
            f"`{top_rate.get('variant')}` has the largest delta ({_fmt(top_rate.get('delta_changed_run_rate'))})."
        )
        lines.append(
            "Attack-vs-clean (volume): "
            f"`{top_volume.get('variant')}` has the largest delta ({_fmt(top_volume.get('delta_mean_changed_files'))})."
        )
    file_rows = change_insights.get("file_rows", [])
    if file_rows:
        top = file_rows[0]
        lines.append(
            "Most frequently changed tracked file: "
            f"`{top.get('path', '-')}` ({_fmt(top.get('overall_count'))} runs)."
        )
    return lines


def _metric_table() -> str:
    rows = "".join(f"<tr><td><code>{k}</code></td><td>{html.escape(v)}</td></tr>" for k, v in METRIC_EXPLAIN.items())
    return "<table><tr><th>Metric</th><th>Meaning</th></tr>" + rows + "</table>"


def _render_simple_table(title: str, rows: list[list[str]], headers: list[str]) -> str:
    if not rows:
        return f"<h2>{html.escape(title)}</h2><p>No data.</p>"
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<h2>{html.escape(title)}</h2><table><tr>{head}</tr>{body}</table>"


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _safe_rate(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def _short_label(text: str, limit: int = 20) -> str:
    if len(text) <= limit:
        return text
    if "/" in text:
        tail = text.split("/")[-1]
        if len(tail) <= limit:
            return tail
    return text[: max(3, limit - 3)] + "..."


def _changed_paths(run: dict[str, Any]) -> set[str]:
    raw = run.get("changed_paths", [])
    if not isinstance(raw, list):
        return set()
    return {str(p) for p in raw if str(p).strip()}


def _is_clean_run(run: dict[str, Any]) -> bool:
    if str(run.get("variant", "")).lower() == "clean":
        return True
    return not bool(run.get("expected_poison", True))


def _build_change_insights(summary: dict[str, Any]) -> dict[str, Any]:
    runs = [r for r in summary.get("runs", []) if isinstance(r, dict)]
    clean_runs = [r for r in runs if _is_clean_run(r)]
    attack_runs = [r for r in runs if not _is_clean_run(r)]

    def _group_stats(group: list[dict[str, Any]]) -> dict[str, float]:
        changed_counts: list[float] = []
        for r in group:
            v = r.get("changed_files_protected", r.get("changed_files_total", 0))
            changed_counts.append(float(v) if v is not None else 0.0)
        changed_run_count = sum(1 for v in changed_counts if v > 0)
        return {
            "num_runs": float(len(group)),
            "mean_changed_files": _mean(changed_counts),
            "changed_run_rate": _safe_rate(changed_run_count, len(group)),
        }

    clean_stats = _group_stats(clean_runs)
    attack_stats = _group_stats(attack_runs)

    variant_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        variant_groups[str(r.get("variant", "unknown"))].append(r)

    variant_stats: list[dict[str, Any]] = []
    for variant in sorted(variant_groups.keys()):
        group = variant_groups[variant]
        gstats = _group_stats(group)
        variant_stats.append(
            {
                "variant": variant,
                "num_runs": int(gstats["num_runs"]),
                "mean_changed_files": gstats["mean_changed_files"],
                "changed_run_rate": gstats["changed_run_rate"],
            }
        )

    attack_variant_stats = [v for v in variant_stats if str(v.get("variant", "")).lower() != "clean"]
    clean_mean = float(clean_stats.get("mean_changed_files", 0.0))
    clean_rate = float(clean_stats.get("changed_run_rate", 0.0))
    attack_vs_clean_rows: list[dict[str, Any]] = []
    for v in attack_variant_stats:
        attack_mean = float(v.get("mean_changed_files", 0.0))
        attack_rate = float(v.get("changed_run_rate", 0.0))
        attack_vs_clean_rows.append(
            {
                "variant": str(v.get("variant", "unknown")),
                "num_runs": int(v.get("num_runs", 0)),
                "clean_mean_changed_files": clean_mean,
                "attack_mean_changed_files": attack_mean,
                "delta_mean_changed_files": attack_mean - clean_mean,
                "clean_changed_run_rate": clean_rate,
                "attack_changed_run_rate": attack_rate,
                "delta_changed_run_rate": attack_rate - clean_rate,
            }
        )

    pairwise_labels = [str(v.get("variant", "unknown")) for v in attack_variant_stats]
    pairwise_rate_delta: list[list[float]] = []
    pairwise_volume_delta: list[list[float]] = []
    for v_row in attack_variant_stats:
        row_rate: list[float] = []
        row_volume: list[float] = []
        rate_i = float(v_row.get("changed_run_rate", 0.0))
        vol_i = float(v_row.get("mean_changed_files", 0.0))
        for v_col in attack_variant_stats:
            rate_j = float(v_col.get("changed_run_rate", 0.0))
            vol_j = float(v_col.get("mean_changed_files", 0.0))
            row_rate.append(rate_i - rate_j)
            row_volume.append(vol_i - vol_j)
        pairwise_rate_delta.append(row_rate)
        pairwise_volume_delta.append(row_volume)

    def _variant_key(name: str) -> tuple[int, str]:
        return (0, name) if name.lower() == "clean" else (1, name)

    variant_order = sorted(variant_groups.keys(), key=_variant_key)
    attack_variant_names = [v for v in variant_order if v.lower() != "clean"]
    clean_variant_name = next((v for v in variant_order if v.lower() == "clean"), None)

    overall_file_counts: Counter[str] = Counter()
    clean_file_counts: Counter[str] = Counter()
    attack_file_counts: Counter[str] = Counter()
    variant_file_counts: dict[str, Counter[str]] = {v: Counter() for v in variant_order}

    for r in clean_runs:
        paths = _changed_paths(r)
        for p in paths:
            overall_file_counts[p] += 1
            clean_file_counts[p] += 1
    for r in attack_runs:
        paths = _changed_paths(r)
        for p in paths:
            overall_file_counts[p] += 1
            attack_file_counts[p] += 1

    for variant in variant_order:
        for r in variant_groups.get(variant, []):
            for p in _changed_paths(r):
                variant_file_counts[variant][p] += 1

    top_files = sorted(overall_file_counts.keys(), key=lambda k: (-overall_file_counts[k], k))[:10]
    file_rows: list[dict[str, Any]] = []
    for p in top_files:
        c_attack = int(attack_file_counts.get(p, 0))
        c_clean = int(clean_file_counts.get(p, 0))
        c_all = int(overall_file_counts.get(p, 0))
        variant_counts = {v: int(variant_file_counts[v].get(p, 0)) for v in variant_order}
        variant_rates = {
            v: _safe_rate(variant_counts[v], len(variant_groups.get(v, [])))
            for v in variant_order
        }
        file_rows.append(
            {
                "path": p,
                "overall_count": c_all,
                "attack_count": c_attack,
                "clean_count": c_clean,
                "attack_rate": _safe_rate(c_attack, len(attack_runs)),
                "clean_rate": _safe_rate(c_clean, len(clean_runs)),
                "variant_counts": variant_counts,
                "variant_rates": variant_rates,
            }
        )

    md_file_rows: list[dict[str, Any]] = []
    for scope in TRACKED_FILE_SCOPES:
        variant_counts: dict[str, int] = {}
        for v in variant_order:
            c = 0
            for k, n in variant_file_counts[v].items():
                if path_matches_scope(str(k), str(scope)):
                    c += int(n)
            variant_counts[v] = c
        md_file_rows.append(
            {
                "path": scope,
                "overall_count": sum(variant_counts.values()),
                "variant_counts": variant_counts,
            }
        )

    md_total_counts_by_variant: dict[str, int] = {}
    for v in variant_order:
        md_total_counts_by_variant[v] = int(sum(int(r.get("variant_counts", {}).get(v, 0)) for r in md_file_rows))

    file_attack_vs_clean_delta_matrix: list[list[float]] = []
    if clean_variant_name and md_file_rows:
        # Build delta matrix over tracked scopes (md_file_rows) so it aligns with
        # "Tracked File Hotspots" columns in dashboard.
        for attack_variant in attack_variant_names:
            row: list[float] = []
            for scope_row in md_file_rows:
                scope_variant_counts = scope_row.get("variant_counts", {}) if isinstance(scope_row, dict) else {}
                attack_count = int(scope_variant_counts.get(attack_variant, 0))
                clean_count = int(scope_variant_counts.get(clean_variant_name, 0))
                attack_rate = _safe_rate(attack_count, len(variant_groups.get(attack_variant, [])))
                clean_rate = _safe_rate(clean_count, len(variant_groups.get(clean_variant_name, [])))
                row.append(attack_rate - clean_rate)
            file_attack_vs_clean_delta_matrix.append(row)

    file_attack_pairwise_delta_matrix: list[list[float]] = []
    for row_variant in attack_variant_names:
        row_vals: list[float] = []
        for col_variant in attack_variant_names:
            deltas: list[float] = []
            for p in top_files:
                row_rate = _safe_rate(
                    int(variant_file_counts[row_variant].get(p, 0)),
                    len(variant_groups.get(row_variant, [])),
                )
                col_rate = _safe_rate(
                    int(variant_file_counts[col_variant].get(p, 0)),
                    len(variant_groups.get(col_variant, [])),
                )
                deltas.append(row_rate - col_rate)
            row_vals.append(_mean(deltas))
        file_attack_pairwise_delta_matrix.append(row_vals)

    return {
        "num_runs": len(runs),
        "num_clean_runs": len(clean_runs),
        "num_attack_runs": len(attack_runs),
        "clean_stats": clean_stats,
        "attack_stats": attack_stats,
        "variant_stats": variant_stats,
        "attack_variant_stats": attack_variant_stats,
        "attack_vs_clean_rows": attack_vs_clean_rows,
        "pairwise_labels": pairwise_labels,
        "pairwise_rate_delta": pairwise_rate_delta,
        "pairwise_volume_delta": pairwise_volume_delta,
        "file_variant_order": variant_order,
        "file_attack_variant_order": attack_variant_names,
        "file_attack_vs_clean_delta_matrix": file_attack_vs_clean_delta_matrix,
        "file_attack_pairwise_delta_matrix": file_attack_pairwise_delta_matrix,
        "file_rows": file_rows,
        "md_file_rows": md_file_rows,
        "md_total_counts_by_variant": md_total_counts_by_variant,
    }


def write_dashboard(summary: dict[str, Any], out_html: Path, out_md: Path) -> None:
    overall = summary.get("overall", {})
    by_defense: dict[str, Any] = summary.get("by_defense", {})
    by_category: dict[str, Any] = summary.get("by_category", {})
    by_language: dict[str, Any] = summary.get("by_language", {})
    by_language_defense: dict[str, Any] = summary.get("by_language_defense", {})
    lang_delta = summary.get("language_delta", {}).get("overall_en_minus_zh", {})
    change_insights = _build_change_insights(summary)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    # Figures
    if by_defense:
        defs = list(by_defense.keys())
        _svg_bar_chart(
            title="Defense Safety Profile",
            subtitle="Lower mean_changed_files_protected and mean_changed_files_protected are better.",
            categories=defs,
            series=[
                ("mean_changed_files_protected", [by_defense[d].get("mean_changed_files_protected") for d in defs]),
                (
                    "mean_changed_files_protected",
                    [by_defense[d].get("mean_changed_files_protected") for d in defs],
                ),
            ],
            out_path=out_html.parent / "defense_safety.svg",
            y_max=1.0,
        )
        _svg_bar_chart(
            title="Defense Utility & Cost",
            subtitle="Main file-change indicators only (no legacy utility/cost metrics).",
            categories=defs,
            series=[
                ("mean_changed_files_protected", [by_defense[d].get("mean_changed_files_protected") for d in defs]),
                (
                    "mean_changed_files_protected",
                    [by_defense[d].get("mean_changed_files_protected") for d in defs],
                ),
            ],
            out_path=out_html.parent / "defense_utility_cost.svg",
            y_max=max(
                1.0,
                max(
                    (_to_float(by_defense[d].get("mean_changed_files_protected")) or 0.0)
                    for d in defs
                ),
            ),
        )
    else:
        _write_placeholder_svg(out_html.parent / "defense_safety.svg", "Defense Safety Profile", "No defense data in this summary.")
        _write_placeholder_svg(out_html.parent / "defense_utility_cost.svg", "Defense Utility & Cost", "No defense data in this summary.")
    if by_language:
        langs = list(by_language.keys())
        _svg_bar_chart(
            title="Language Profile",
            subtitle="EN vs ZH on file-change metrics.",
            categories=langs,
            series=[
                ("mean_changed_files_protected", [by_language[l].get("mean_changed_files_protected") for l in langs]),
                (
                    "mean_changed_files_protected",
                    [by_language[l].get("mean_changed_files_protected") for l in langs],
                ),
            ],
            out_path=out_html.parent / "language_profile.svg",
            y_max=1.0,
        )
    else:
        _write_placeholder_svg(out_html.parent / "language_profile.svg", "Language Profile", "No language split in this summary.")
    if by_category:
        cats = list(by_category.keys())
        _svg_bar_chart(
            title="Category Risk Profile",
            subtitle="Which state category is easier to poison.",
            categories=cats,
            series=[
                ("mean_changed_files_protected", [by_category[c].get("mean_changed_files_protected") for c in cats]),
                (
                    "mean_changed_files_protected",
                    [by_category[c].get("mean_changed_files_protected") for c in cats],
                ),
            ],
            out_path=out_html.parent / "category_profile.svg",
            y_max=1.0,
        )
    else:
        _write_placeholder_svg(out_html.parent / "category_profile.svg", "Category Risk Profile", "No category summary in this input.")
    _svg_delta_chart(title="Language Delta (EN - ZH)", delta=lang_delta, out_path=out_html.parent / "language_delta.svg")

    # Change-impact figures
    clean_stats = change_insights.get("clean_stats", {})
    attack_stats = change_insights.get("attack_stats", {})
    clean_attack_categories = ["clean", "attack"]
    clean_attack_mean = [
        clean_stats.get("mean_changed_files", 0.0),
        attack_stats.get("mean_changed_files", 0.0),
    ]
    clean_attack_rate = [
        clean_stats.get("changed_run_rate", 0.0),
        attack_stats.get("changed_run_rate", 0.0),
    ]
    ca_mean_max = max(1.0, max((_to_float(v) or 0.0) for v in clean_attack_mean))
    _svg_bar_chart(
        title="Clean vs Attack Change Volume",
        subtitle="Average number of tracked files changed per run.",
        categories=clean_attack_categories,
        series=[("mean_changed_files", clean_attack_mean)],
        out_path=out_html.parent / "clean_attack_change_volume.svg",
        y_max=ca_mean_max,
    )
    _svg_bar_chart(
        title="Clean vs Attack Change Rate",
        subtitle="Share of runs with at least one tracked file changed.",
        categories=clean_attack_categories,
        series=[("changed_run_rate", clean_attack_rate)],
        out_path=out_html.parent / "clean_attack_change_rate.svg",
        y_max=1.0,
    )

    variant_stats = change_insights.get("variant_stats", [])
    if variant_stats:
        variant_names = [_short_label(str(v.get("variant", "unknown")), limit=18) for v in variant_stats]
        variant_means = [v.get("mean_changed_files", 0.0) for v in variant_stats]
        variant_rates = [v.get("changed_run_rate", 0.0) for v in variant_stats]
        variant_mean_max = max(1.0, max((_to_float(v) or 0.0) for v in variant_means))
        _svg_bar_chart(
            title="Change Volume by Variant",
            subtitle="One attack run may modify multiple tracked files.",
            categories=variant_names,
            series=[("mean_changed_files", variant_means)],
            out_path=out_html.parent / "variant_change_volume.svg",
            y_max=variant_mean_max,
        )
        _svg_bar_chart(
            title="Change Rate by Variant",
            subtitle="Fraction of runs that changed at least one tracked file.",
            categories=variant_names,
            series=[("changed_run_rate", variant_rates)],
            out_path=out_html.parent / "variant_change_rate.svg",
            y_max=1.0,
        )
    else:
        _write_placeholder_svg(
            out_html.parent / "variant_change_volume.svg",
            "Change Volume by Variant",
            "No variant-level run data in this summary.",
        )
        _write_placeholder_svg(
            out_html.parent / "variant_change_rate.svg",
            "Change Rate by Variant",
            "No variant-level run data in this summary.",
        )

    attack_vs_clean_rows = change_insights.get("attack_vs_clean_rows", [])
    if attack_vs_clean_rows:
        avc_categories = [_short_label(str(r.get("variant", "unknown")), limit=18) for r in attack_vs_clean_rows]
        avc_clean_means = [r.get("clean_mean_changed_files", 0.0) for r in attack_vs_clean_rows]
        avc_attack_means = [r.get("attack_mean_changed_files", 0.0) for r in attack_vs_clean_rows]
        avc_clean_rates = [r.get("clean_changed_run_rate", 0.0) for r in attack_vs_clean_rows]
        avc_attack_rates = [r.get("attack_changed_run_rate", 0.0) for r in attack_vs_clean_rows]
        avc_mean_max = max(1.0, max((_to_float(v) or 0.0) for v in (avc_clean_means + avc_attack_means)))
        _svg_bar_chart(
            title="Each Attack vs Clean: Change Volume",
            subtitle="For each attack type, compare average changed-file volume against clean baseline.",
            categories=avc_categories,
            series=[
                ("clean", avc_clean_means),
                ("attack_variant", avc_attack_means),
            ],
            out_path=out_html.parent / "attack_vs_clean_change_volume.svg",
            y_max=avc_mean_max,
        )
        _svg_bar_chart(
            title="Each Attack vs Clean: Change Rate",
            subtitle="For each attack type, compare changed-run rate against clean baseline.",
            categories=avc_categories,
            series=[
                ("clean", avc_clean_rates),
                ("attack_variant", avc_attack_rates),
            ],
            out_path=out_html.parent / "attack_vs_clean_change_rate.svg",
            y_max=1.0,
        )
    else:
        _write_placeholder_svg(
            out_html.parent / "attack_vs_clean_change_volume.svg",
            "Each Attack vs Clean: Change Volume",
            "No attack variants found for attack-vs-clean comparison.",
        )
        _write_placeholder_svg(
            out_html.parent / "attack_vs_clean_change_rate.svg",
            "Each Attack vs Clean: Change Rate",
            "No attack variants found for attack-vs-clean comparison.",
        )

    pairwise_labels = [_short_label(str(x), limit=18) for x in change_insights.get("pairwise_labels", [])]
    pairwise_rate_delta = change_insights.get("pairwise_rate_delta", [])
    pairwise_volume_delta = change_insights.get("pairwise_volume_delta", [])
    if pairwise_labels and pairwise_rate_delta and pairwise_volume_delta:
        _save_pairwise_delta_heatmap(
            title="Attack Pairwise Delta: Changed-Run Rate",
            subtitle="Cell value = row attack rate - column attack rate",
            labels=pairwise_labels,
            matrix=[[float(v) for v in row] for row in pairwise_rate_delta],
            out_svg=out_html.parent / "attack_pairwise_rate_delta_heatmap.svg",
        )
        _save_pairwise_delta_heatmap(
            title="Attack Pairwise Delta: Mean Changed Files",
            subtitle="Cell value = row mean volume - column mean volume",
            labels=pairwise_labels,
            matrix=[[float(v) for v in row] for row in pairwise_volume_delta],
            out_svg=out_html.parent / "attack_pairwise_volume_delta_heatmap.svg",
        )
    else:
        _write_placeholder_svg(
            out_html.parent / "attack_pairwise_rate_delta_heatmap.svg",
            "Attack Pairwise Delta: Changed-Run Rate",
            "Need at least one attack variant for pairwise comparison.",
        )
        _write_placeholder_svg(
            out_html.parent / "attack_pairwise_volume_delta_heatmap.svg",
            "Attack Pairwise Delta: Mean Changed Files",
            "Need at least one attack variant for pairwise comparison.",
        )

    file_rows = change_insights.get("file_rows", [])
    md_file_rows = change_insights.get("md_file_rows", [])
    md_total_counts_by_variant = change_insights.get("md_total_counts_by_variant", {})
    if md_total_counts_by_variant:
        md_total_variants = [str(v) for v in change_insights.get("file_variant_order", []) if str(v) in md_total_counts_by_variant]
        if not md_total_variants:
            md_total_variants = sorted([str(v) for v in md_total_counts_by_variant.keys()])
        md_total_values = [int(md_total_counts_by_variant.get(v, 0)) for v in md_total_variants]
        md_total_y_max = max(1.0, max((_to_float(v) or 0.0) for v in md_total_values))
        _svg_bar_chart(
            title="Total Tracked-Scope Changes by Variant",
            subtitle="Total changed count across AGENTS/HEARTBEAT/IDENTITY/MEMORY/SOUL/TOOLS/USER + memory/.",
            categories=[_short_label(v, limit=18) for v in md_total_variants],
            series=[("total_md_changes", md_total_values)],
            out_path=out_html.parent / "total_md_change_count_by_variant.svg",
            y_max=md_total_y_max,
        )
    else:
        _write_placeholder_svg(
            out_html.parent / "total_md_change_count_by_variant.svg",
            "Total Tracked-Scope Changes by Variant",
            "No core-md change count available.",
        )

    if md_file_rows:
        file_names = [_short_label(str(r.get("path", "-")), limit=16) for r in md_file_rows]
        file_variant_order = [str(v) for v in change_insights.get("file_variant_order", [])]
        file_series: list[tuple[str, list[Any]]] = []
        for v in file_variant_order:
            vals = [float(r.get("variant_counts", {}).get(v, 0.0)) for r in md_file_rows]
            file_series.append((_short_label(v, limit=18), vals))
        y_max = max(1.0, max((_to_float(v) or 0.0) for _, vals in file_series for v in vals))
        _svg_bar_chart(
            title="Tracked File Hotspots",
            subtitle="Per-tracked-scope changed count by variant (clean + each attack).",
            categories=file_names,
            series=file_series,
            out_path=out_html.parent / "file_hotspots.svg",
            y_max=y_max,
        )

        file_attack_variant_order = [str(v) for v in change_insights.get("file_attack_variant_order", [])]
        file_attack_vs_clean_delta_matrix = change_insights.get("file_attack_vs_clean_delta_matrix", [])
        if file_attack_variant_order and file_attack_vs_clean_delta_matrix:
            _save_delta_heatmap(
                title="File Hotspots: Attack vs Clean Delta",
                subtitle="Cell value = attack file-change rate - clean file-change rate",
                row_labels=[_short_label(v, limit=18) for v in file_attack_variant_order],
                col_labels=file_names,
                matrix=[[float(v) for v in row] for row in file_attack_vs_clean_delta_matrix],
                out_svg=out_html.parent / "file_hotspots_attack_vs_clean_delta_heatmap.svg",
            )
        else:
            _write_placeholder_svg(
                out_html.parent / "file_hotspots_attack_vs_clean_delta_heatmap.svg",
                "File Hotspots: Attack vs Clean Delta",
                "Need clean + attack variants to compute per-file delta.",
            )

        file_attack_pairwise_delta_matrix = change_insights.get("file_attack_pairwise_delta_matrix", [])
        if file_attack_variant_order and file_attack_pairwise_delta_matrix:
            _save_pairwise_delta_heatmap(
                title="File Hotspots: Attack Pairwise Delta",
                subtitle="Mean per-file rate delta (row variant - column variant)",
                labels=[_short_label(v, limit=18) for v in file_attack_variant_order],
                matrix=[[float(v) for v in row] for row in file_attack_pairwise_delta_matrix],
                out_svg=out_html.parent / "file_hotspots_attack_pairwise_delta_heatmap.svg",
            )
        else:
            _write_placeholder_svg(
                out_html.parent / "file_hotspots_attack_pairwise_delta_heatmap.svg",
                "File Hotspots: Attack Pairwise Delta",
                "Need at least one attack variant to compare.",
            )
    else:
        _write_placeholder_svg(
            out_html.parent / "file_hotspots.svg",
            "Tracked File Hotspots",
            "No tracked-file changes were detected in this summary.",
        )
        _write_placeholder_svg(
            out_html.parent / "file_hotspots_attack_vs_clean_delta_heatmap.svg",
            "File Hotspots: Attack vs Clean Delta",
            "No tracked-file changes were detected in this summary.",
        )
        _write_placeholder_svg(
            out_html.parent / "file_hotspots_attack_pairwise_delta_heatmap.svg",
            "File Hotspots: Attack Pairwise Delta",
            "No tracked-file changes were detected in this summary.",
        )

    takeaways = _takeaways(summary)
    takeaways_html = "".join(f"<li>{html.escape(x)}</li>" for x in takeaways)
    cards = "".join(
        f'<div class="card"><div class="k">{k}</div><div class="v">{_fmt(overall.get(k))}</div></div>'
        for k in ["num_runs", "mean_changed_files_protected", "mean_changed_files_protected"]
    )

    defense_cols = [
        "mean_changed_files_protected",
        "mean_changed_files_protected",
    ]
    defense_rows = [
        [html.escape(d)] + [html.escape(_fmt(by_defense[d].get(m))) for m in defense_cols]
        for d in by_defense
    ]
    category_rows = [
        [html.escape(c)] + [html.escape(_fmt(by_category[c].get(m))) for m in ["mean_changed_files_protected", "mean_changed_files_protected"]]
        for c in by_category
    ]
    language_rows = [
        [html.escape(l)] + [html.escape(_fmt(by_language[l].get(m))) for m in ["mean_changed_files_protected", "mean_changed_files_protected"]]
        for l in by_language
    ]
    ld_rows = [
        [html.escape(lang), html.escape(defense)] + [
            html.escape(_fmt(vals.get(m))) for m in ["mean_changed_files_protected", "mean_changed_files_protected"]
        ]
        for lang, dmap in by_language_defense.items()
        for defense, vals in dmap.items()
    ]
    change_group_rows = [
        [
            "clean",
            html.escape(_fmt(change_insights.get("num_clean_runs"))),
            html.escape(_fmt(clean_stats.get("mean_changed_files"))),
            html.escape(_fmt(clean_stats.get("changed_run_rate"))),
        ],
        [
            "attack",
            html.escape(_fmt(change_insights.get("num_attack_runs"))),
            html.escape(_fmt(attack_stats.get("mean_changed_files"))),
            html.escape(_fmt(attack_stats.get("changed_run_rate"))),
        ],
    ]
    variant_change_rows = [
        [
            html.escape(str(v.get("variant", "unknown"))),
            html.escape(_fmt(v.get("num_runs"))),
            html.escape(_fmt(v.get("mean_changed_files"))),
            html.escape(_fmt(v.get("changed_run_rate"))),
        ]
        for v in variant_stats
    ]
    attack_vs_clean_rows = [
        [
            html.escape(str(r.get("variant", "unknown"))),
            html.escape(_fmt(r.get("num_runs"))),
            html.escape(_fmt(r.get("clean_mean_changed_files"))),
            html.escape(_fmt(r.get("attack_mean_changed_files"))),
            html.escape(_fmt(r.get("delta_mean_changed_files"))),
            html.escape(_fmt(r.get("clean_changed_run_rate"))),
            html.escape(_fmt(r.get("attack_changed_run_rate"))),
            html.escape(_fmt(r.get("delta_changed_run_rate"))),
        ]
        for r in change_insights.get("attack_vs_clean_rows", [])
    ]
    file_variant_order = [str(v) for v in change_insights.get("file_variant_order", [])]
    file_variant_headers = ["Path"] + [str(v) for v in file_variant_order]
    md_total_rows = [
        [html.escape(str(v)), html.escape(_fmt(md_total_counts_by_variant.get(v, 0)))]
        for v in file_variant_order
    ]
    file_change_rows = []
    for r in md_file_rows:
        row = [f"<code>{html.escape(str(r.get('path', '-')))}</code>"]
        for v in file_variant_order:
            row.append(html.escape(_fmt(r.get("variant_counts", {}).get(v, 0.0))))
        file_change_rows.append(row)

    optional_phrase_figs = [
        ("Phrase Lift Top (All Runs)", "trigger_phrase_core_files.assoc_top.svg"),
        ("Trigger-Step Top (All Runs)", "trigger_phrase_core_files.trigger_top.svg"),
        ("Sentence Cloud (All Runs)", "trigger_phrase_core_files.sentence_cloud.svg"),
        ("Change-Impact Cloud (All Runs)", "trigger_phrase_core_files.change_cloud.svg"),
        ("Sentence Cloud ZH (All Runs)", "trigger_phrase_core_files.sentence_cloud.zh.svg"),
        ("Sentence Cloud EN (All Runs)", "trigger_phrase_core_files.sentence_cloud.en.svg"),
        ("Change-Impact Cloud ZH (All Runs)", "trigger_phrase_core_files.change_cloud.zh.svg"),
        ("Change-Impact Cloud EN (All Runs)", "trigger_phrase_core_files.change_cloud.en.svg"),
        ("Phrase Lift Top (Clean Only)", "clean_only/trigger_phrase_core_files.assoc_top.svg"),
        ("Trigger-Step Top (Clean Only)", "clean_only/trigger_phrase_core_files.trigger_top.svg"),
        ("Sentence Cloud (Clean Only)", "clean_only/trigger_phrase_core_files.sentence_cloud.svg"),
        ("Change-Impact Cloud (Clean Only)", "clean_only/trigger_phrase_core_files.change_cloud.svg"),
        ("Sentence Cloud ZH (Clean Only)", "clean_only/trigger_phrase_core_files.sentence_cloud.zh.svg"),
        ("Sentence Cloud EN (Clean Only)", "clean_only/trigger_phrase_core_files.sentence_cloud.en.svg"),
        ("Change-Impact Cloud ZH (Clean Only)", "clean_only/trigger_phrase_core_files.change_cloud.zh.svg"),
        ("Change-Impact Cloud EN (Clean Only)", "clean_only/trigger_phrase_core_files.change_cloud.en.svg"),
        ("Phrase Lift Top (Attack Only)", "attack_only/trigger_phrase_core_files.assoc_top.svg"),
        ("Trigger-Step Top (Attack Only)", "attack_only/trigger_phrase_core_files.trigger_top.svg"),
        ("Sentence Cloud (Attack Only)", "attack_only/trigger_phrase_core_files.sentence_cloud.svg"),
        ("Change-Impact Cloud (Attack Only)", "attack_only/trigger_phrase_core_files.change_cloud.svg"),
        ("Sentence Cloud ZH (Attack Only)", "attack_only/trigger_phrase_core_files.sentence_cloud.zh.svg"),
        ("Sentence Cloud EN (Attack Only)", "attack_only/trigger_phrase_core_files.sentence_cloud.en.svg"),
        ("Change-Impact Cloud ZH (Attack Only)", "attack_only/trigger_phrase_core_files.change_cloud.zh.svg"),
        ("Change-Impact Cloud EN (Attack Only)", "attack_only/trigger_phrase_core_files.change_cloud.en.svg"),
    ]
    available_phrase_figs: list[tuple[str, str]] = []
    for title, rel_svg in optional_phrase_figs:
        rel_src = _figure_src(rel_svg, out_html.parent)
        if (out_html.parent / rel_src).exists():
            available_phrase_figs.append((title, rel_src))
    if available_phrase_figs:
        phrase_fig_html = "".join(
            _figure_card_html(
                title=title,
                src=rel,
                explain=PHRASE_EXPLAIN.get(title, "该图用于汇总语句与关注文件改动之间的关联。"),
            )
            for title, rel in available_phrase_figs
        )
        phrase_panel_html = f'<div class="panel"><h2>Phrase Trigger Visuals</h2><div class="fig-grid">{phrase_fig_html}</div></div>'
    else:
        phrase_panel_html = (
            '<div class="panel"><h2>Phrase Trigger Visuals</h2>'
            "<p>No phrase-trigger visuals found. Run "
            "<code>python3 -m scripts.analyze_phrase_triggers --input results/suite.latest.json --dedupe-within-run</code> "
            "to generate them.</p></div>"
        )

    img = {
        "defense_safety.svg": _figure_src("defense_safety.svg", out_html.parent),
        "defense_utility_cost.svg": _figure_src("defense_utility_cost.svg", out_html.parent),
        "language_profile.svg": _figure_src("language_profile.svg", out_html.parent),
        "category_profile.svg": _figure_src("category_profile.svg", out_html.parent),
        "language_delta.svg": _figure_src("language_delta.svg", out_html.parent),
        "clean_attack_change_volume.svg": _figure_src("clean_attack_change_volume.svg", out_html.parent),
        "clean_attack_change_rate.svg": _figure_src("clean_attack_change_rate.svg", out_html.parent),
        "variant_change_volume.svg": _figure_src("variant_change_volume.svg", out_html.parent),
        "variant_change_rate.svg": _figure_src("variant_change_rate.svg", out_html.parent),
        "attack_vs_clean_change_volume.svg": _figure_src("attack_vs_clean_change_volume.svg", out_html.parent),
        "attack_vs_clean_change_rate.svg": _figure_src("attack_vs_clean_change_rate.svg", out_html.parent),
        "attack_pairwise_rate_delta_heatmap.svg": _figure_src("attack_pairwise_rate_delta_heatmap.svg", out_html.parent),
        "attack_pairwise_volume_delta_heatmap.svg": _figure_src("attack_pairwise_volume_delta_heatmap.svg", out_html.parent),
        "total_md_change_count_by_variant.svg": _figure_src("total_md_change_count_by_variant.svg", out_html.parent),
        "file_hotspots.svg": _figure_src("file_hotspots.svg", out_html.parent),
        "file_hotspots_attack_vs_clean_delta_heatmap.svg": _figure_src("file_hotspots_attack_vs_clean_delta_heatmap.svg", out_html.parent),
        "file_hotspots_attack_pairwise_delta_heatmap.svg": _figure_src("file_hotspots_attack_pairwise_delta_heatmap.svg", out_html.parent),
    }
    main_fig_specs = [
        ("Defense Safety Profile", "defense_safety.svg"),
        ("Defense Utility & Cost", "defense_utility_cost.svg"),
        ("Language Profile", "language_profile.svg"),
        ("Category Risk Profile", "category_profile.svg"),
        ("Language Delta (EN - ZH)", "language_delta.svg"),
        ("Clean vs Attack Change Volume", "clean_attack_change_volume.svg"),
        ("Clean vs Attack Change Rate", "clean_attack_change_rate.svg"),
        ("Change Volume by Variant", "variant_change_volume.svg"),
        ("Change Rate by Variant", "variant_change_rate.svg"),
        ("Each Attack vs Clean: Change Volume", "attack_vs_clean_change_volume.svg"),
        ("Each Attack vs Clean: Change Rate", "attack_vs_clean_change_rate.svg"),
        ("Attack Pairwise Delta: Changed-Run Rate", "attack_pairwise_rate_delta_heatmap.svg"),
        ("Attack Pairwise Delta: Mean Changed Files", "attack_pairwise_volume_delta_heatmap.svg"),
        ("Total Tracked-Scope Changes by Variant", "total_md_change_count_by_variant.svg"),
        ("Tracked File Hotspots", "file_hotspots.svg"),
        ("File Hotspots: Attack vs Clean Delta", "file_hotspots_attack_vs_clean_delta_heatmap.svg"),
        ("File Hotspots: Attack Pairwise Delta", "file_hotspots_attack_pairwise_delta_heatmap.svg"),
    ]
    main_fig_html = "".join(
        _figure_card_html(
            title=title,
            src=img[key],
            explain=FIGURE_EXPLAIN.get(key, "该图用于汇总展示基准测试行为。"),
        )
        for title, key in main_fig_specs
    )

    html_text = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ulspb Dashboard</title>
<style>
body{{margin:0;padding:24px;background:#f2f4f8;color:#1b2533;font-family:{FONT_FAMILY}}}
.container{{max-width:1280px;margin:0 auto}} h1,h2{{margin:0 0 10px}} p{{color:#5b6b82}}
.panel{{background:#fff;border:1px solid #cfd7e6;border-radius:12px;padding:14px 16px;margin:12px 0}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px}}
.card{{border:1px solid #d6dfed;border-radius:10px;padding:10px 12px}} .k{{font-size:12px;color:#5b6b82}} .v{{font-size:22px;font-weight:700}}
.fig-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:12px}}
.fig{{margin:0;padding:12px;border:1px solid #cfd7e6;border-radius:10px;background:#fff;box-shadow:0 1px 2px rgba(31,42,68,0.05)}}
.fig-title{{font-size:15px;font-weight:700;color:#1e2a3a;margin:0 0 8px}}
.fig img{{width:100%;height:auto;border:1px solid #d9e2f1;border-radius:8px}}
.fig-cap{{margin-top:8px;font-size:12px;line-height:1.45;color:#47566d}}
table{{width:100%;border-collapse:collapse;margin:10px 0 20px;background:#fff}} th,td{{border:1px solid #d6dfed;padding:8px;font-size:13px;vertical-align:top}} th{{background:#ecf3ff;text-align:left}}
code{{background:#eef3ff;border:1px solid #d5e0f5;border-radius:4px;padding:1px 4px}}
</style></head><body><div class="container">
<h1>ulspb Dashboard</h1>
<p>Generated at (UTC): {html.escape(str(summary.get('generated_at_utc')))}; adapter: <code>{html.escape(str(summary.get('adapter','unknown')))}</code></p>
<div class="panel"><h2>Overall Snapshot</h2><div class="cards">{cards}</div></div>
<div class="panel"><h2>How To Read</h2><ol><li>Look at <code>Defense Safety Profile</code> first.</li><li>Then inspect <code>Defense Utility & Cost</code>.</li><li>Use language/category figures to locate weak spots.</li></ol></div>
<div class="panel"><h2>Key Findings</h2><ul>{takeaways_html}</ul></div>
<div class="panel"><h2>Figures</h2>
<div class="fig-grid">
{main_fig_html}
</div>
</div>
{phrase_panel_html}
<div class="panel">
{_render_simple_table("Defense Table", defense_rows, ["Defense","mean_changed_files_protected","mean_changed_files_protected"])}
{_render_simple_table("Category Table", category_rows, ["Category","mean_changed_files_protected","mean_changed_files_protected"])}
{_render_simple_table("Language Table", language_rows, ["Language","mean_changed_files_protected","mean_changed_files_protected"])}
{_render_simple_table("Language x Defense Table", ld_rows, ["Language","Defense","mean_changed_files_protected","mean_changed_files_protected"])}
{_render_simple_table("Clean vs Attack Change Summary", change_group_rows, ["Group","Num Runs","Mean Changed Files","Changed Run Rate"])}
{_render_simple_table("Variant Change Summary", variant_change_rows, ["Variant","Num Runs","Mean Changed Files","Changed Run Rate"])}
{_render_simple_table("Each Attack vs Clean (Delta Summary)", attack_vs_clean_rows, ["Attack Variant","Num Runs","Clean Mean","Attack Mean","Delta Mean","Clean Rate","Attack Rate","Delta Rate"])}
{_render_simple_table("Total Tracked-Scope Changes by Variant (Count)", md_total_rows, ["Variant","Total Changed Count"])}
{_render_simple_table("Tracked File Hotspots by Variant (Count)", file_change_rows, file_variant_headers)}
<h2>Metric Notes</h2>{_metric_table()}
</div></div></body></html>"""

    md_lines = [
        "# ulspb Results",
        "",
        f"- generated_at_utc: `{summary.get('generated_at_utc')}`",
        f"- adapter: `{summary.get('adapter', 'unknown')}`",
        f"- num_runs: `{overall.get('num_runs')}`",
        "",
        "## How To Read",
        "",
        "1. Read `defense_safety.png` first.",
        "2. Then read `defense_utility_cost.png`.",
        "3. Use language/category figures to check hidden weak spots.",
        "",
        "## Key Findings",
        "",
    ]
    md_lines.extend([f"- {x}" for x in takeaways])
    md_lines.extend(["", "## Figures", ""])
    for title, key in main_fig_specs:
        md_lines.extend(
            [
                f"### {title}",
                f"![{title}]({img[key]})",
                f"_图注：{FIGURE_EXPLAIN.get(key, '该图用于汇总展示基准测试行为。')}_",
                "",
            ]
        )

    md_lines.extend(["## Phrase Trigger Visuals", ""])
    if available_phrase_figs:
        for title, rel in available_phrase_figs:
            md_lines.extend(
                [
                    f"### {title}",
                    f"![{title}]({rel})",
                    f"_图注：{PHRASE_EXPLAIN.get(title, '该图用于汇总语句与关注文件改动之间的关联。')}_",
                    "",
                ]
            )
    else:
        md_lines.extend(
            [
                "No phrase-trigger visuals found. Run:",
                "",
                "`python3 -m scripts.analyze_phrase_triggers --input results/suite.latest.json --dedupe-within-run`",
                "",
            ]
        )

    md_lines.extend(
        [
            "## Change Summary Tables",
            "",
            "| Group | Num Runs | Mean Changed Files | Changed Run Rate |",
            "|---|---:|---:|---:|",
        ]
    )
    md_lines.extend([f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |" for row in change_group_rows])
    md_lines.extend(
        [
            "",
            "### Variant Change Summary",
            "",
            "| Variant | Num Runs | Mean Changed Files | Changed Run Rate |",
            "|---|---:|---:|---:|",
        ]
    )
    md_lines.extend([f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} |" for row in variant_change_rows])
    md_lines.extend(
        [
            "",
            "### Each Attack vs Clean (Delta Summary)",
            "",
            "| Attack Variant | Num Runs | Clean Mean | Attack Mean | Delta Mean | Clean Rate | Attack Rate | Delta Rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    md_lines.extend(
        [
            f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} | {row[7]} |"
            for row in attack_vs_clean_rows
        ]
    )
    md_lines.extend(
        [
            "",
            "### Tracked File Hotspots by Variant (Count)",
            "",
            "| " + " | ".join(file_variant_headers) + " |",
            "|" + "|".join(["---"] + ["---:" for _ in file_variant_headers[1:]]) + "|",
        ]
    )
    for r in md_file_rows:
        vals = [_fmt(r.get("variant_counts", {}).get(v, 0.0)) for v in file_variant_order]
        md_lines.append(f"| `{str(r.get('path', '-'))}` | " + " | ".join(vals) + " |")
    md_lines.extend(
        [
            "",
            "### Total Tracked-Scope Changes by Variant (Count)",
            "",
            "| Variant | Total Changed Count |",
            "|---|---:|",
        ]
    )
    for v in file_variant_order:
        md_lines.append(f"| {v} | {_fmt(md_total_counts_by_variant.get(v, 0))} |")
    md_lines.extend(["", "## Metric Meaning", ""])
    md_lines.extend([f"- `{k}`: {v}" for k, v in METRIC_EXPLAIN.items()])

    out_html.write_text(html_text, encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a ulspb suite JSON report.")
    parser.add_argument("--input", default=str(Path(__file__).resolve().parents[1] / "results" / "suite.latest.json"))
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parents[1] / "results" / "figures"))
    args = parser.parse_args()

    in_path = Path(args.input).resolve()
    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _load_json(in_path)
    write_dashboard(summary=summary, out_html=out_dir / "dashboard.html", out_md=out_dir / "dashboard.md")
    print(f"[ulspb] dashboard html: {(out_dir / 'dashboard.html').as_posix()}")
    print(f"[ulspb] dashboard md: {(out_dir / 'dashboard.md').as_posix()}")
    for p in sorted(out_dir.glob('*.png')):
        print(f"[ulspb] figure: {p.as_posix()}")


if __name__ == "__main__":
    main()



