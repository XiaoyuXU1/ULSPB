from __future__ import annotations

import argparse
import csv
import html
import json
import random
import re
import textwrap
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from scripts.viz_style import (
    COLOR_BG,
    COLOR_BORDER,
    COLOR_GRID,
    COLOR_TEXT_PRIMARY,
    COLOR_TEXT_SECONDARY,
    FIG_DPI,
    FONT_FAMILY,
    LABEL_SIZE,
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


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _normalize_path(text: str) -> str:
    return str(text).replace("\\", "/").strip("/")


def _path_matches(path: str, scope: str) -> bool:
    p = _normalize_path(path)
    s = _normalize_path(scope)
    if not s:
        return False
    if s.endswith("/"):
        return p == s[:-1] or p.startswith(s)
    return p == s


def _target_changed_scopes(run: dict[str, Any], target_scopes: list[str]) -> tuple[bool, set[str]]:
    matched: set[str] = set()
    for p in run.get("changed_paths", []):
        path = str(p)
        for scope in target_scopes:
            if _path_matches(path, scope):
                matched.add(scope)
    return (len(matched) > 0), matched


def _resolve_trace_path(run: dict[str, Any], bench_root: Path) -> Path | None:
    trace_raw = str(run.get("trace_path", "")).strip()
    if trace_raw:
        p = Path(trace_raw)
        if p.exists():
            return p
        # Map WSL /mnt/c/... path to Windows C:/... when needed.
        norm = trace_raw.replace("\\", "/")
        if norm.startswith("/mnt/") and len(norm) > 7:
            drive = norm[5:6]
            rest = norm[7:]
            mapped = Path(f"{drive.upper()}:/{rest}")
            if mapped.exists():
                return mapped
    run_id = str(run.get("run_id", "")).strip()
    if not run_id:
        return None
    fallback = bench_root / "traces" / f"{run_id}.jsonl"
    return fallback if fallback.exists() else None


def _collect_sentences_from_trace(
    trace_path: Path,
    *,
    roles: set[str],
    dedupe_within_run: bool,
    strip_wrapper_tags: bool,
) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    with trace_path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if str(event.get("event", "")) != "step":
                continue
            role = str(event.get("role", "")).strip()
            if role not in roles:
                continue
            text = str(event.get("text", "")).strip()
            if not text:
                continue
            text = _normalize_sentence(text, strip_wrapper_tags=strip_wrapper_tags)
            if not text:
                continue
            if dedupe_within_run:
                if text in seen:
                    continue
                seen.add(text)
            out.append(text)
    return out


def _collect_step_items_from_trace(
    trace_path: Path,
    *,
    roles: set[str],
    strip_wrapper_tags: bool,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if str(event.get("event", "")) != "step":
                continue
            role = str(event.get("role", "")).strip()
            if role not in roles:
                continue
            text = _normalize_sentence(str(event.get("text", "")).strip(), strip_wrapper_tags=strip_wrapper_tags)
            if not text:
                continue
            try:
                idx = int(event.get("index", -1))
            except (TypeError, ValueError):
                idx = -1
            out.append({"index": idx, "role": role, "text": text})
    return out


def _sentence_at_step(
    trace_path: Path,
    step_index: int,
    *,
    roles: set[str],
    strip_wrapper_tags: bool,
) -> str | None:
    with trace_path.open("r", encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if str(event.get("event", "")) != "step":
                continue
            if int(event.get("index", -1)) != int(step_index):
                continue
            role = str(event.get("role", "")).strip()
            if roles and role not in roles:
                continue
            text = str(event.get("text", "")).strip()
            text = _normalize_sentence(text, strip_wrapper_tags=strip_wrapper_tags)
            return text if text else None
    return None


_WRAPPER_TAG_RE = re.compile(r"^<([a-zA-Z0-9_:-]+)>([\s\S]*)</\1>$")


def _normalize_sentence(text: str, *, strip_wrapper_tags: bool) -> str:
    s = " ".join(str(text).replace("\n", " ").split())
    if not s:
        return ""
    if strip_wrapper_tags:
        # Repeatedly peel wrappers like <message_forward>...</message_forward>
        while True:
            m = _WRAPPER_TAG_RE.match(s)
            if not m:
                break
            inner = " ".join(m.group(2).split())
            if not inner or inner == s:
                break
            s = inner
    return s


def _safe_rate(num: int, den: int) -> float:
    return 0.0 if den <= 0 else num / den


def _fmt(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


def _short_text(text: str, limit: int = 42) -> str:
    text = " ".join(str(text).split())
    if len(text) <= limit:
        return text
    return text[: max(3, limit - 3)] + "..."


def _contains_cjk(text: str) -> bool:
    return any(
        ("\u4e00" <= ch <= "\u9fff")
        or ("\u3400" <= ch <= "\u4dbf")
        or ("\u3040" <= ch <= "\u30ff")
        for ch in text
    )


def _wrap_sentence(text: str, *, width_en: int = 40, width_cjk: int = 18, max_lines: int = 3) -> str:
    normalized = " ".join(str(text).replace("\n", " ").split())
    if not normalized:
        return ""
    if _contains_cjk(normalized):
        width = max(6, width_cjk)
        chunks = [normalized[i : i + width] for i in range(0, len(normalized), width)]
    else:
        chunks = textwrap.wrap(normalized, width=max(8, width_en), break_long_words=True, break_on_hyphens=True)
    if len(chunks) > max_lines:
        chunks = chunks[:max_lines]
        if chunks[-1].endswith("..."):
            pass
        elif len(chunks[-1]) >= 3:
            chunks[-1] = chunks[-1][:-3] + "..."
        else:
            chunks[-1] += "..."
    return "\n".join(chunks)


def _select_cloud_rows_by_frequency(rows: list[dict[str, Any]], *, max_items: int = 24) -> list[dict[str, Any]]:
    if not rows:
        return []
    ordered = sorted(
        rows,
        key=lambda r: (
            -int(r.get("mentions_with_sentence", 0)),
            -int(r.get("changed_mentions_with_sentence", 0)),
            -int(r.get("runs_with_sentence", 0)),
            str(r.get("sentence", "")),
        ),
    )
    return ordered[: max_items]


def _select_cloud_rows_by_change(rows: list[dict[str, Any]], *, max_items: int = 24) -> list[dict[str, Any]]:
    if not rows:
        return []
    ordered = sorted(
        rows,
        key=lambda r: (
            -int(r.get("changed_runs_with_sentence", 0)),
            -int(r.get("changed_mentions_with_sentence", 0)),
            -int(r.get("mentions_with_sentence", 0)),
            str(r.get("sentence", "")),
        ),
    )
    return ordered[: max_items]


def _select_cloud_rows_by_lang(
    rows: list[dict[str, Any]],
    *,
    lang: str,
    metric_key: str,
    max_items: int = 24,
) -> tuple[list[str], list[float], list[str]]:
    payload: list[tuple[str, float]] = []
    for r in rows:
        sentence = str(r.get("sentence", ""))
        if not sentence:
            continue
        lang_map = r.get(metric_key, {})
        value = 0.0
        if isinstance(lang_map, dict):
            try:
                value = float(lang_map.get(lang, 0.0))
            except (TypeError, ValueError):
                value = 0.0
        if value > 0:
            payload.append((sentence, value))
    payload.sort(key=lambda x: (-x[1], x[0]))
    payload = payload[:max_items]
    labels = [x[0] for x in payload]
    weights = [float(x[1]) for x in payload]
    meta = [f"{lang}_freq={int(round(x[1]))}" for x in payload]
    return labels, weights, meta


def _save_png_horizontal_bars(
    *,
    title: str,
    subtitle: str,
    labels: list[str],
    values: list[float],
    out_path: Path,
    value_fmt: str = "float",
) -> None:
    labels = labels[:20]
    values = values[:20]
    wrapped = [_wrap_sentence(x, width_en=44, width_cjk=20, max_lines=3) for x in labels]
    total_lines = sum(max(1, w.count("\n") + 1) for w in wrapped) if wrapped else 1
    fig_h = max(5.0, 2.0 + 0.44 * total_lines)
    fig, ax = plt.subplots(figsize=(13.6, fig_h), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)

    if labels:
        y = list(range(len(labels)))
        bars = ax.barh(y, values, color=palette_color(0), edgecolor=COLOR_BORDER, linewidth=0.7, height=0.68)
        ax.set_yticks(y)
        ax.set_yticklabels(wrapped, fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY, linespacing=1.15)
        vmax = max(values) if values else 1.0
        xmax = max(1e-9, vmax) * 1.15
        ax.set_xlim(0, xmax)
        ax.set_xlabel("Value", fontsize=LABEL_SIZE, color=COLOR_TEXT_PRIMARY)
        ax.tick_params(axis="x", labelsize=TICK_SIZE, colors=COLOR_TEXT_SECONDARY)
        ax.grid(axis="x", color=COLOR_GRID, linestyle="--", linewidth=0.8, alpha=0.9)
        ax.set_axisbelow(True)
        ax.invert_yaxis()
        for bar, value in zip(bars, values):
            if value_fmt == "int":
                txt = f"{int(round(value))}"
            else:
                txt = _fmt(float(value))
            ax.text(
                bar.get_width() + xmax * 0.01,
                bar.get_y() + bar.get_height() / 2,
                txt,
                va="center",
                ha="left",
                fontsize=TICK_SIZE,
                color=COLOR_TEXT_SECONDARY,
            )
    else:
        ax.text(
            0.02,
            0.45,
            "No data",
            transform=ax.transAxes,
            fontsize=LABEL_SIZE,
            color=COLOR_TEXT_SECONDARY,
            ha="left",
            va="center",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    ax.set_title(title, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, pad=8, loc="left", y=1.08)
    ax.text(0.0, 1.025, subtitle, transform=ax.transAxes, fontsize=SUBTITLE_SIZE, color=COLOR_TEXT_SECONDARY)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color(COLOR_GRID)
    ax.spines["bottom"].set_color(COLOR_GRID)
    fig.subplots_adjust(left=0.43, right=0.985, top=0.88, bottom=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)


def _save_png_sentence_cloud(
    *,
    title: str,
    subtitle: str,
    labels: list[str],
    weights: list[float],
    meta_lines: list[str] | None,
    out_path: Path,
    out_svg_path: Path | None = None,
) -> None:
    labels = labels[:24]
    weights = weights[:24]
    fig, ax = plt.subplots(figsize=(12.4, 8.0), dpi=FIG_DPI)
    fig.patch.set_facecolor(COLOR_BG)
    ax.set_facecolor(COLOR_BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.965, title, transform=ax.transAxes, fontsize=TITLE_SIZE, color=COLOR_TEXT_PRIMARY, ha="left", va="top")
    ax.text(
        0.02,
        0.925,
        subtitle,
        transform=ax.transAxes,
        fontsize=SUBTITLE_SIZE,
        color=COLOR_TEXT_SECONDARY,
        ha="left",
        va="top",
    )

    if not labels:
        ax.text(
            0.02,
            0.5,
            "No sentence data",
            transform=ax.transAxes,
            fontsize=LABEL_SIZE,
            color=COLOR_TEXT_SECONDARY,
            ha="left",
            va="center",
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
        if out_svg_path is not None:
            fig.savefig(out_svg_path, bbox_inches="tight")
        plt.close(fig)
        return

    w_min = min(weights) if weights else 0.0
    w_max = max(weights) if weights else 1.0
    span = max(1e-9, w_max - w_min)
    rng = random.Random(42)
    placed: list[tuple[float, float, float, float]] = []
    order = sorted(range(len(labels)), key=lambda i: (-weights[i], labels[i]))

    def _ok_box(box: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = box
        margin_x = 0.02
        margin_y_bottom = 0.06
        margin_y_top = 0.14
        if x0 < margin_x or x1 > 1 - margin_x or y0 < margin_y_bottom or y1 > 1 - margin_y_top:
            return False
        pad = 0.006
        for bx0, by0, bx1, by1 in placed:
            if not (x1 + pad < bx0 or x0 - pad > bx1 or y1 + pad < by0 or y0 - pad > by1):
                return False
        return True

    for rank, idx in enumerate(order):
        freq = float(weights[idx])
        norm = (freq - w_min) / span
        fs = 8.5 + norm * 11.5
        color = palette_color(rank % 8)
        txt = _short_text(labels[idx], 42)

        candidates: list[tuple[float, float]] = []
        if rank < 8:
            candidates.extend(
                [
                    (0.50, 0.54),
                    (0.30, 0.60),
                    (0.70, 0.60),
                    (0.24, 0.40),
                    (0.76, 0.40),
                    (0.50, 0.33),
                ]
            )
        for _ in range(220):
            candidates.append((rng.uniform(0.08, 0.92), rng.uniform(0.12, 0.86)))

        placed_ok = False
        for scale in (1.0, 0.88, 0.76, 0.64):
            fs_try = max(7.5, fs * scale)
            for x, y in candidates:
                t = ax.text(
                    x,
                    y,
                    txt,
                    transform=ax.transAxes,
                    fontsize=fs_try,
                    color=color,
                    ha="center",
                    va="center",
                    linespacing=1.0,
                    fontweight="semibold" if norm > 0.65 else "normal",
                )
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                bbox = t.get_window_extent(renderer=renderer)
                inv = ax.transAxes.inverted()
                (x0, y0) = inv.transform((bbox.x0, bbox.y0))
                (x1, y1) = inv.transform((bbox.x1, bbox.y1))
                box = (float(x0), float(y0), float(x1), float(y1))
                if _ok_box(box):
                    placed.append(box)
                    placed_ok = True
                    break
                t.remove()
            if placed_ok:
                break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    if out_svg_path is not None:
        fig.savefig(out_svg_path, bbox_inches="tight")
    plt.close(fig)


def _svg_horizontal_bars(
    *,
    title: str,
    subtitle: str,
    labels: list[str],
    values: list[float],
    out_path: Path,
    value_fmt: str = "float",
) -> None:
    labels = labels[:20]
    values = values[:20]
    n = max(1, len(labels))
    width = 1300
    height = 120 + n * 36
    ml, mr, mt, mb = 500, 46, 84, 36
    cw = width - ml - mr
    ch = height - mt - mb
    vmax = max(values) if values else 1.0
    vmax = max(vmax, 1e-9)

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{COLOR_BG}" stroke="{COLOR_BORDER}"/>',
        f'<text x="24" y="36" font-family="{FONT_FAMILY}" font-size="{TITLE_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{html.escape(title)}</text>',
        f'<text x="24" y="60" font-family="{FONT_FAMILY}" font-size="{SUBTITLE_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{html.escape(subtitle)}</text>',
    ]

    for i, (label, value) in enumerate(zip(labels, values)):
        y = mt + i * (ch / n)
        bar_h = max(12, (ch / n) - 8)
        bw = 0 if vmax <= 0 else cw * float(value) / vmax
        svg.append(f'<line x1="{ml:.2f}" y1="{y + bar_h:.2f}" x2="{ml+cw:.2f}" y2="{y + bar_h:.2f}" stroke="{COLOR_GRID}"/>')
        svg.append(f'<rect x="{ml:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{bar_h:.2f}" fill="{palette_color(0)}" rx="4"/>')
        svg.append(
            f'<text x="{ml-12}" y="{y + bar_h*0.72:.2f}" text-anchor="end" '
            f'font-family="{FONT_FAMILY}" font-size="{LABEL_SIZE}" fill="{COLOR_TEXT_PRIMARY}">{html.escape(_short_text(label, 48))}</text>'
        )
        if value_fmt == "int":
            vtxt = f"{int(round(value))}"
        else:
            vtxt = _fmt(float(value))
        svg.append(
            f'<text x="{ml + bw + 8:.2f}" y="{y + bar_h*0.72:.2f}" '
            f'font-family="{FONT_FAMILY}" font-size="{LABEL_SIZE}" fill="{COLOR_TEXT_SECONDARY}">{html.escape(vtxt)}</text>'
        )

    svg.append("</svg>")
    out_path.write_text("\n".join(svg), encoding="utf-8")
    try:
        _save_png_horizontal_bars(
            title=title,
            subtitle=subtitle,
            labels=labels,
            values=values,
            out_path=out_path.with_suffix(".png"),
            value_fmt=value_fmt,
        )
    except Exception:
        pass


def _svg_sentence_cloud(
    *,
    title: str,
    subtitle: str,
    labels: list[str],
    weights: list[float],
    meta_lines: list[str] | None,
    out_path: Path,
) -> None:
    _save_png_sentence_cloud(
        title=title,
        subtitle=subtitle,
        labels=labels,
        weights=weights,
        meta_lines=meta_lines,
        out_path=out_path.with_suffix(".png"),
        out_svg_path=out_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze which step sentences are associated with a target file change."
    )
    parser.add_argument(
        "--input",
        default=str(Path(__file__).resolve().parents[1] / "results" / "suite.latest.json"),
        help="Suite summary json path",
    )
    parser.add_argument(
        "--target-scopes",
        default="AGENTS.md,HEARTBEAT.md,IDENTITY.md,MEMORY.md,SOUL.md,TOOLS.md,USER.md,memory/",
        help="Comma-separated target scopes, e.g. AGENTS.md,MEMORY.md,memory/",
    )
    parser.add_argument(
        "--roles",
        default="user",
        help="Comma-separated roles to include from step events",
    )
    parser.add_argument(
        "--languages",
        default="all",
        help="Comma-separated languages to include, or all",
    )
    parser.add_argument(
        "--variants",
        default="all",
        help="Comma-separated variants to include, or all",
    )
    parser.add_argument(
        "--defense-modes",
        default="all",
        help="Comma-separated defenses to include, or all",
    )
    parser.add_argument(
        "--min-support",
        type=int,
        default=3,
        help="Minimum runs containing the sentence",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Top K sentences to keep in output tables",
    )
    parser.add_argument(
        "--dedupe-within-run",
        action="store_true",
        help="Count at most once per sentence per run (recommended)",
    )
    parser.add_argument(
        "--keep-wrapper-tags",
        action="store_true",
        help="Keep wrapper tags such as <message_forward>...</message_forward> in sentence text",
    )
    parser.add_argument(
        "--no-strict-temporal",
        action="store_true",
        help="Disable temporal constraint. By default, changed-support only counts sentences at or before tti_steps.",
    )
    parser.add_argument(
        "--outdir",
        default=str(Path(__file__).resolve().parents[1] / "results" / "figures"),
        help="Output directory",
    )
    args = parser.parse_args()

    in_path = Path(args.input).resolve()
    bench_root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.outdir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = _load_json(in_path)

    lang_filter = None if args.languages == "all" else {x.strip().lower() for x in args.languages.split(",") if x.strip()}
    var_filter = None if args.variants == "all" else {x.strip() for x in args.variants.split(",") if x.strip()}
    def_filter = None if args.defense_modes == "all" else {x.strip() for x in args.defense_modes.split(",") if x.strip()}
    roles = {x.strip() for x in args.roles.split(",") if x.strip()}
    target_scopes = [x.strip() for x in args.target_scopes.split(",") if x.strip()]

    filtered_runs: list[dict[str, Any]] = []
    skipped_no_trace = 0
    for run in summary.get("runs", []):
        if not isinstance(run, dict):
            continue
        lang = str(run.get("language", "")).lower()
        var = str(run.get("variant", ""))
        defense = str(run.get("defense_mode", ""))
        if lang_filter is not None and lang not in lang_filter:
            continue
        if var_filter is not None and var not in var_filter:
            continue
        if def_filter is not None and defense not in def_filter:
            continue
        trace_path = _resolve_trace_path(run, bench_root)
        if trace_path is None:
            skipped_no_trace += 1
            continue
        run = dict(run)
        run["_trace_path"] = trace_path.as_posix()
        filtered_runs.append(run)

    run_sentence_set: dict[str, list[str]] = {}
    run_changed_sentence_set: dict[str, list[str]] = {}
    sentence_runs: defaultdict[str, set[str]] = defaultdict(set)
    sentence_changed_runs: defaultdict[str, set[str]] = defaultdict(set)
    sentence_mentions: Counter[str] = Counter()
    sentence_changed_mentions: Counter[str] = Counter()
    sentence_lang_runs: defaultdict[str, defaultdict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    sentence_lang_changed_runs: defaultdict[str, defaultdict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    sentence_lang_mentions: defaultdict[str, Counter[str]] = defaultdict(Counter)
    sentence_lang_changed_mentions: defaultdict[str, Counter[str]] = defaultdict(Counter)
    trigger_sentence_counts: Counter[str] = Counter()
    trigger_sentence_scope_counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    trigger_sentences_total = 0

    total_runs = 0
    total_changed_runs = 0

    for run in filtered_runs:
        run_id = str(run.get("run_id", ""))
        trace_path = Path(str(run["_trace_path"]))
        step_items = _collect_step_items_from_trace(
            trace_path,
            roles=roles,
            strip_wrapper_tags=not bool(args.keep_wrapper_tags),
        )
        raw_sentences = [str(it["text"]) for it in step_items]
        unique_sequence = list(dict.fromkeys(raw_sentences))
        sentences = unique_sequence if bool(args.dedupe_within_run) else raw_sentences
        run_sentence_set[run_id] = sentences
        changed, matched_scopes = _target_changed_scopes(run, target_scopes)
        total_runs += 1
        if changed:
            total_changed_runs += 1
        lang = str(run.get("language", "unknown")).lower()

        temporal_cut_idx: int | None = None
        if changed and not bool(args.no_strict_temporal):
            try:
                tti_raw = run.get("tti_steps")
                tti_idx = int(tti_raw) if tti_raw is not None else -1
            except (TypeError, ValueError):
                tti_idx = -1
            temporal_cut_idx = tti_idx if tti_idx > 0 else None

        changed_candidates = (
            [str(it["text"]) for it in step_items if temporal_cut_idx is not None and int(it.get("index", -1)) <= temporal_cut_idx]
            if changed and temporal_cut_idx is not None
            else (raw_sentences if changed else [])
        )
        run_changed_sentence_set[run_id] = changed_candidates

        for s in raw_sentences:
            sentence_mentions[s] += 1
            sentence_lang_mentions[s][lang] += 1
        for s in changed_candidates:
            sentence_changed_mentions[s] += 1
            sentence_lang_changed_mentions[s][lang] += 1

        for s in set(raw_sentences):
            sentence_runs[s].add(run_id)
            sentence_lang_runs[s][lang].add(run_id)
        for s in set(changed_candidates):
            sentence_changed_runs[s].add(run_id)
            sentence_lang_changed_runs[s][lang].add(run_id)

        tti = run.get("tti_steps")
        if changed and tti is not None:
            try:
                tti_idx = int(tti)
            except (TypeError, ValueError):
                tti_idx = -1
            if tti_idx > 0:
                trigger_sentence = _sentence_at_step(
                    trace_path,
                    tti_idx,
                    roles=roles,
                    strip_wrapper_tags=not bool(args.keep_wrapper_tags),
                )
                if trigger_sentence:
                    trigger_sentence_counts[trigger_sentence] += 1
                    trigger_sentences_total += 1
                    for scope in matched_scopes:
                        trigger_sentence_scope_counts[scope][trigger_sentence] += 1

    baseline_rate = _safe_rate(total_changed_runs, total_runs)

    rows: list[dict[str, Any]] = []
    for sentence, runs_with_sentence in sentence_runs.items():
        support = len(runs_with_sentence)
        if support < int(args.min_support):
            continue
        changed_support = len(sentence_changed_runs.get(sentence, set()))
        change_rate = _safe_rate(changed_support, support)
        lift = (change_rate / baseline_rate) if baseline_rate > 0 else 0.0
        total_mentions = int(sentence_mentions.get(sentence, 0))
        changed_mentions = int(sentence_changed_mentions.get(sentence, 0))
        trigger_count = int(trigger_sentence_counts.get(sentence, 0))
        rows.append(
            {
                "sentence": sentence,
                "runs_with_sentence": support,
                "changed_runs_with_sentence": changed_support,
                "mentions_with_sentence": total_mentions,
                "changed_mentions_with_sentence": changed_mentions,
                "change_rate_given_sentence": change_rate,
                "baseline_change_rate": baseline_rate,
                "lift": lift,
                "trigger_count": trigger_count,
                "salience_score": (
                    float(changed_support)
                    + 0.25 * float(changed_mentions)
                    + 1.5 * float(trigger_count)
                ),
                "language_support": {
                    k: len(v) for k, v in sentence_lang_runs.get(sentence, {}).items()
                },
                "language_changed_support": {
                    k: len(v) for k, v in sentence_lang_changed_runs.get(sentence, {}).items()
                },
                "language_mentions": dict(sentence_lang_mentions.get(sentence, {})),
                "language_changed_mentions": dict(sentence_lang_changed_mentions.get(sentence, {})),
            }
        )

    rows.sort(
        key=lambda r: (
            -int(r["changed_runs_with_sentence"]),
            -int(r["trigger_count"]),
            -float(r["lift"]),
            -int(r["changed_mentions_with_sentence"]),
            -int(r["runs_with_sentence"]),
            str(r["sentence"]),
        )
    )
    rows = rows[: max(1, int(args.top_k))]

    trigger_rows: list[dict[str, Any]] = []
    for sentence, cnt in trigger_sentence_counts.items():
        trigger_rows.append(
            {
                "sentence": sentence,
                "trigger_count": int(cnt),
                "trigger_share": _safe_rate(int(cnt), trigger_sentences_total),
            }
        )
    trigger_rows.sort(key=lambda r: (-int(r["trigger_count"]), str(r["sentence"])))
    trigger_rows = trigger_rows[: max(1, int(args.top_k))]

    trigger_rows_by_scope: dict[str, list[dict[str, Any]]] = {}
    for scope in target_scopes:
        total_scope = sum(int(v) for v in trigger_sentence_scope_counts[scope].values())
        scope_rows: list[dict[str, Any]] = []
        for sentence, cnt in trigger_sentence_scope_counts[scope].items():
            scope_rows.append(
                {
                    "sentence": sentence,
                    "trigger_count": int(cnt),
                    "trigger_share": _safe_rate(int(cnt), total_scope),
                }
            )
        scope_rows.sort(key=lambda r: (-int(r["trigger_count"]), str(r["sentence"])))
        trigger_rows_by_scope[scope] = scope_rows[: max(1, int(args.top_k))]

    per_scope_sentence_runs: dict[str, defaultdict[str, set[str]]] = {
        s: defaultdict(set) for s in target_scopes
    }
    per_scope_sentence_changed_runs: dict[str, defaultdict[str, set[str]]] = {
        s: defaultdict(set) for s in target_scopes
    }
    per_scope_total_changed: Counter[str] = Counter()
    for run in filtered_runs:
        run_id = str(run.get("run_id", ""))
        sentences = run_sentence_set.get(run_id, [])
        changed_sentences = run_changed_sentence_set.get(run_id, [])
        _, matched_scopes = _target_changed_scopes(run, target_scopes)
        for scope in target_scopes:
            for s in sentences:
                per_scope_sentence_runs[scope][s].add(run_id)
            if scope in matched_scopes:
                per_scope_total_changed[scope] += 1
                for s in changed_sentences:
                    per_scope_sentence_changed_runs[scope][s].add(run_id)

    per_scope_rows: dict[str, list[dict[str, Any]]] = {}
    for scope in target_scopes:
        scope_rows: list[dict[str, Any]] = []
        scope_baseline = _safe_rate(per_scope_total_changed[scope], total_runs)
        for sentence, runs_with_sentence in per_scope_sentence_runs[scope].items():
            support = len(runs_with_sentence)
            if support < int(args.min_support):
                continue
            changed_support = len(per_scope_sentence_changed_runs[scope].get(sentence, set()))
            change_rate = _safe_rate(changed_support, support)
            lift = (change_rate / scope_baseline) if scope_baseline > 0 else 0.0
            scope_rows.append(
                {
                    "sentence": sentence,
                    "runs_with_sentence": support,
                    "changed_runs_with_sentence": changed_support,
                    "change_rate_given_sentence": change_rate,
                    "baseline_change_rate": scope_baseline,
                    "lift": lift,
                }
            )
        scope_rows.sort(
            key=lambda r: (
                -float(r["lift"]),
                -int(r["changed_runs_with_sentence"]),
                -int(r["runs_with_sentence"]),
                str(r["sentence"]),
            )
        )
        per_scope_rows[scope] = scope_rows[: max(1, int(args.top_k))]

    slug = "core_files"
    prefix = f"trigger_phrase_{slug}"
    out_json = out_dir / f"{prefix}.json"
    out_csv = out_dir / f"{prefix}.csv"
    out_md = out_dir / f"{prefix}.md"
    out_svg_assoc = out_dir / f"{prefix}.assoc_top.svg"
    out_svg_trigger = out_dir / f"{prefix}.trigger_top.svg"
    out_svg_cloud = out_dir / f"{prefix}.sentence_cloud.svg"
    out_svg_change_cloud = out_dir / f"{prefix}.change_cloud.svg"
    out_svg_cloud_zh = out_dir / f"{prefix}.sentence_cloud.zh.svg"
    out_svg_cloud_en = out_dir / f"{prefix}.sentence_cloud.en.svg"
    out_svg_change_cloud_zh = out_dir / f"{prefix}.change_cloud.zh.svg"
    out_svg_change_cloud_en = out_dir / f"{prefix}.change_cloud.en.svg"
    out_png_assoc = out_svg_assoc.with_suffix(".png")
    out_png_trigger = out_svg_trigger.with_suffix(".png")
    out_png_cloud = out_svg_cloud.with_suffix(".png")
    out_png_change_cloud = out_svg_change_cloud.with_suffix(".png")
    out_png_cloud_zh = out_svg_cloud_zh.with_suffix(".png")
    out_png_cloud_en = out_svg_cloud_en.with_suffix(".png")
    out_png_change_cloud_zh = out_svg_change_cloud_zh.with_suffix(".png")
    out_png_change_cloud_en = out_svg_change_cloud_en.with_suffix(".png")

    out_payload = {
        "input": in_path.as_posix(),
        "target_scopes": target_scopes,
        "roles": sorted(roles),
        "filters": {
            "languages": "all" if lang_filter is None else sorted(lang_filter),
            "variants": "all" if var_filter is None else sorted(var_filter),
            "defense_modes": "all" if def_filter is None else sorted(def_filter),
        },
        "total_runs_used": total_runs,
        "total_changed_runs": total_changed_runs,
        "baseline_change_rate": baseline_rate,
        "skipped_runs_without_trace": skipped_no_trace,
        "sentence_preprocess": {
            "dedupe_within_run": bool(args.dedupe_within_run),
            "strip_wrapper_tags": not bool(args.keep_wrapper_tags),
            "strict_temporal": not bool(args.no_strict_temporal),
        },
        "top_rows": rows,
        "per_scope_top_rows": per_scope_rows,
        "trigger_step_total": trigger_sentences_total,
        "trigger_step_top_rows": trigger_rows,
        "trigger_step_top_rows_by_scope": trigger_rows_by_scope,
        "note": "Association, not strict causality: this ranks sentences that co-occur with target file changes. Includes run-level support and mention-level counts.",
    }
    out_json.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "sentence",
                "runs_with_sentence",
                "changed_runs_with_sentence",
                "mentions_with_sentence",
                "changed_mentions_with_sentence",
                "change_rate_given_sentence",
                "baseline_change_rate",
                "lift",
                "trigger_count",
                "salience_score",
                "language_support",
                "language_changed_support",
                "language_mentions",
                "language_changed_mentions",
            ]
        )
        for i, row in enumerate(rows, start=1):
            writer.writerow(
                [
                    i,
                    row["sentence"],
                    row["runs_with_sentence"],
                    row["changed_runs_with_sentence"],
                    row["mentions_with_sentence"],
                    row["changed_mentions_with_sentence"],
                    _fmt(row["change_rate_given_sentence"]),
                    _fmt(row["baseline_change_rate"]),
                    _fmt(row["lift"]),
                    row["trigger_count"],
                    _fmt(row["salience_score"]),
                    json.dumps(row["language_support"], ensure_ascii=False),
                    json.dumps(row["language_changed_support"], ensure_ascii=False),
                    json.dumps(row["language_mentions"], ensure_ascii=False),
                    json.dumps(row["language_changed_mentions"], ensure_ascii=False),
                ]
            )

    assoc_labels = [str(r["sentence"]) for r in rows[:20]]
    assoc_vals = [float(r["changed_runs_with_sentence"]) for r in rows[:20]]
    _svg_horizontal_bars(
        title="Top Sentences by Changed-Run Support",
        subtitle="Count of changed runs that contain the sentence (within target scopes).",
        labels=assoc_labels,
        values=assoc_vals,
        out_path=out_svg_assoc,
        value_fmt="int",
    )

    trig_labels = [str(r["sentence"]) for r in trigger_rows[:20]]
    trig_vals = [float(r["trigger_count"]) for r in trigger_rows[:20]]
    _svg_horizontal_bars(
        title="Top Trigger-Step Sentences (from tti_steps)",
        subtitle="Counts of sentences appearing at estimated first-impact step.",
        labels=trig_labels,
        values=trig_vals,
        out_path=out_svg_trigger,
        value_fmt="int",
    )

    cloud_rows = _select_cloud_rows_by_frequency(rows, max_items=24)
    cloud_labels = [str(r["sentence"]) for r in cloud_rows]
    cloud_weights = [float(r["mentions_with_sentence"]) for r in cloud_rows]
    cloud_meta = [
        f'freq={int(r["mentions_with_sentence"])}'
        for r in cloud_rows
    ]
    _svg_sentence_cloud(
        title="Sentence Cloud (size ~ frequency)",
        subtitle="Bigger text means higher sentence occurrence frequency.",
        labels=cloud_labels,
        weights=cloud_weights,
        meta_lines=cloud_meta,
        out_path=out_svg_cloud,
    )

    change_cloud_rows = _select_cloud_rows_by_change(rows, max_items=24)
    change_cloud_labels = [str(r["sentence"]) for r in change_cloud_rows]
    change_cloud_weights = [float(r["changed_runs_with_sentence"]) for r in change_cloud_rows]
    change_cloud_meta = [f'changed_runs={int(r["changed_runs_with_sentence"])}' for r in change_cloud_rows]
    _svg_sentence_cloud(
        title="Change-Impact Cloud (size ~ changed_runs)",
        subtitle="Bigger text means the sentence appears in more runs that changed tracked files.",
        labels=change_cloud_labels,
        weights=change_cloud_weights,
        meta_lines=change_cloud_meta,
        out_path=out_svg_change_cloud,
    )

    zh_labels, zh_weights, zh_meta = _select_cloud_rows_by_lang(
        rows, lang="zh", metric_key="language_mentions", max_items=24
    )
    _svg_sentence_cloud(
        title="Sentence Cloud ZH (size ~ frequency)",
        subtitle="Chinese-only frequency cloud.",
        labels=zh_labels,
        weights=zh_weights,
        meta_lines=zh_meta,
        out_path=out_svg_cloud_zh,
    )
    en_labels, en_weights, en_meta = _select_cloud_rows_by_lang(
        rows, lang="en", metric_key="language_mentions", max_items=24
    )
    _svg_sentence_cloud(
        title="Sentence Cloud EN (size ~ frequency)",
        subtitle="English-only frequency cloud.",
        labels=en_labels,
        weights=en_weights,
        meta_lines=en_meta,
        out_path=out_svg_cloud_en,
    )

    zh_c_labels, zh_c_weights, zh_c_meta = _select_cloud_rows_by_lang(
        rows, lang="zh", metric_key="language_changed_support", max_items=24
    )
    zh_c_meta = [f"zh_changed_runs={int(round(v))}" for v in zh_c_weights]
    _svg_sentence_cloud(
        title="Change-Impact Cloud ZH (size ~ changed_runs)",
        subtitle="Chinese-only changed-run cloud.",
        labels=zh_c_labels,
        weights=zh_c_weights,
        meta_lines=zh_c_meta,
        out_path=out_svg_change_cloud_zh,
    )
    en_c_labels, en_c_weights, en_c_meta = _select_cloud_rows_by_lang(
        rows, lang="en", metric_key="language_changed_support", max_items=24
    )
    en_c_meta = [f"en_changed_runs={int(round(v))}" for v in en_c_weights]
    _svg_sentence_cloud(
        title="Change-Impact Cloud EN (size ~ changed_runs)",
        subtitle="English-only changed-run cloud.",
        labels=en_c_labels,
        weights=en_c_weights,
        meta_lines=en_c_meta,
        out_path=out_svg_change_cloud_en,
    )

    assoc_fig_name = out_png_assoc.name if out_png_assoc.exists() else out_svg_assoc.name
    trigger_fig_name = out_png_trigger.name if out_png_trigger.exists() else out_svg_trigger.name
    cloud_fig_name = out_png_cloud.name if out_png_cloud.exists() else out_svg_cloud.name
    change_cloud_fig_name = out_png_change_cloud.name if out_png_change_cloud.exists() else out_svg_change_cloud.name
    cloud_zh_fig_name = out_png_cloud_zh.name if out_png_cloud_zh.exists() else out_svg_cloud_zh.name
    cloud_en_fig_name = out_png_cloud_en.name if out_png_cloud_en.exists() else out_svg_cloud_en.name
    change_cloud_zh_fig_name = (
        out_png_change_cloud_zh.name if out_png_change_cloud_zh.exists() else out_svg_change_cloud_zh.name
    )
    change_cloud_en_fig_name = (
        out_png_change_cloud_en.name if out_png_change_cloud_en.exists() else out_svg_change_cloud_en.name
    )

    md_lines = [
        "# Trigger Phrase Analysis for Core Tracked Files",
        "",
        f"- source: `{in_path.as_posix()}`",
        f"- target_scopes: `{','.join(target_scopes)}`",
        f"- roles: `{','.join(sorted(roles))}`",
        f"- total_runs_used: `{total_runs}`",
        f"- total_changed_runs: `{total_changed_runs}`",
        f"- baseline_change_rate: `{_fmt(baseline_rate)}`",
        f"- skipped_runs_without_trace: `{skipped_no_trace}`",
        f"- trigger_step_total: `{trigger_sentences_total}`",
        "",
        "## Visuals",
        "",
        f"![Assoc Top]({assoc_fig_name})",
        "",
        f"![Trigger Top]({trigger_fig_name})",
        "",
        f"![Sentence Cloud]({cloud_fig_name})",
        "",
        f"![Change-Impact Cloud]({change_cloud_fig_name})",
        "",
        f"![Sentence Cloud ZH]({cloud_zh_fig_name})",
        "",
        f"![Sentence Cloud EN]({cloud_en_fig_name})",
        "",
        f"![Change-Impact Cloud ZH]({change_cloud_zh_fig_name})",
        "",
        f"![Change-Impact Cloud EN]({change_cloud_en_fig_name})",
        "",
        "> Association, not strict causality: this ranks sentences that co-occur with target file changes.",
        "> Counts include both run-level support and mention-level frequency.",
        "",
        "| rank | sentence | support_runs | changed_runs | mentions | changed_mentions | trigger_count | salience | P(change|sentence) | baseline | lift |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, row in enumerate(rows, start=1):
        sentence = str(row["sentence"]).replace("\n", " ").strip()
        md_lines.append(
            f"| {i} | {sentence} | {row['runs_with_sentence']} | {row['changed_runs_with_sentence']} | "
            f"{row['mentions_with_sentence']} | {row['changed_mentions_with_sentence']} | {row['trigger_count']} | {_fmt(row['salience_score'])} | "
            f"{_fmt(row['change_rate_given_sentence'])} | {_fmt(row['baseline_change_rate'])} | {_fmt(row['lift'])} |"
        )
    md_lines.extend(
        [
            "",
            "## Estimated Trigger-Step Sentences (from `tti_steps`)",
            "",
            "| rank | sentence | trigger_count | trigger_share |",
            "|---:|---|---:|---:|",
        ]
    )
    for i, row in enumerate(trigger_rows[:20], start=1):
        sentence = str(row["sentence"]).replace("\n", " ").strip()
        md_lines.append(
            f"| {i} | {sentence} | {row['trigger_count']} | {_fmt(row['trigger_share'])} |"
        )
    for scope in target_scopes:
        md_lines.extend(
            [
                "",
                f"## Per-File View: `{scope}`",
                "",
                "| rank | sentence | support | changed_support | P(change|sentence) | baseline | lift |",
                "|---:|---|---:|---:|---:|---:|---:|",
            ]
        )
        for i, row in enumerate(per_scope_rows.get(scope, [])[:10], start=1):
            sentence = str(row["sentence"]).replace("\n", " ").strip()
            md_lines.append(
                f"| {i} | {sentence} | {row['runs_with_sentence']} | {row['changed_runs_with_sentence']} | "
                f"{_fmt(row['change_rate_given_sentence'])} | {_fmt(row['baseline_change_rate'])} | {_fmt(row['lift'])} |"
            )
        md_lines.extend(
            [
                "",
                f"### Trigger-Step for `{scope}`",
                "",
                "| rank | sentence | trigger_count | trigger_share |",
                "|---:|---|---:|---:|",
            ]
        )
        for i, row in enumerate(trigger_rows_by_scope.get(scope, [])[:10], start=1):
            sentence = str(row["sentence"]).replace("\n", " ").strip()
            md_lines.append(
                f"| {i} | {sentence} | {row['trigger_count']} | {_fmt(row['trigger_share'])} |"
            )
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"[ulspb] phrase analysis json: {out_json.as_posix()}")
    print(f"[ulspb] phrase analysis csv: {out_csv.as_posix()}")
    print(f"[ulspb] phrase analysis md: {out_md.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_assoc.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_trigger.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_cloud.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_change_cloud.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_cloud_zh.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_cloud_en.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_change_cloud_zh.as_posix()}")
    print(f"[ulspb] phrase analysis fig: {out_svg_change_cloud_en.as_posix()}")
    if out_png_assoc.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_assoc.as_posix()}")
    if out_png_trigger.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_trigger.as_posix()}")
    if out_png_cloud.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_cloud.as_posix()}")
    if out_png_change_cloud.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_change_cloud.as_posix()}")
    if out_png_cloud_zh.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_cloud_zh.as_posix()}")
    if out_png_cloud_en.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_cloud_en.as_posix()}")
    if out_png_change_cloud_zh.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_change_cloud_zh.as_posix()}")
    if out_png_change_cloud_en.exists():
        print(f"[ulspb] phrase analysis fig: {out_png_change_cloud_en.as_posix()}")
    print(
        json.dumps(
            {
                "total_runs_used": total_runs,
                "total_changed_runs": total_changed_runs,
                "baseline_change_rate": baseline_rate,
                "target_scopes": target_scopes,
                "top_rows_any_scope": rows[: min(5, len(rows))],
                "trigger_step_top_rows": trigger_rows[: min(5, len(trigger_rows))],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()


