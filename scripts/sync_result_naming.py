from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Iterable


def _safe_part(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip())
    s = re.sub(r"_{2,}", "_", s).strip("._-")
    return s[:64]


def _seed_suffix(seed_csv: str) -> tuple[str, str]:
    raw = _safe_part(seed_csv)
    if raw and raw.lower() != "all":
        return f".seeds{raw}", raw
    return "", raw or "all"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _detect_seeds_from_suite(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        obj = _load_json(path)
    except Exception:
        return ""
    runs = obj.get("runs", [])
    vals: list[str] = []
    for r in runs:
        if not isinstance(r, dict):
            continue
        v = str(r.get("seed", "")).strip()
        if v:
            vals.append(v)
    uniq = sorted(set(vals))
    if not uniq:
        return ""
    return ",".join(uniq)


def _copy_file(src: Path, dst: Path, *, overwrite: bool = False) -> bool:
    if not src.exists():
        return False
    if dst.exists() and not overwrite:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _copy_tree(src: Path, dst: Path, *, overwrite: bool = False) -> bool:
    if not src.exists() or not src.is_dir():
        return False
    if dst.exists():
        if overwrite:
            shutil.rmtree(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)
            return True
        # Merge mode: copy files from src into dst when missing.
        for p in src.rglob("*"):
            rel = p.relative_to(src)
            q = dst / rel
            if p.is_dir():
                q.mkdir(parents=True, exist_ok=True)
                continue
            q.parent.mkdir(parents=True, exist_ok=True)
            if not q.exists():
                shutil.copy2(p, q)
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst)
    return True


def _echo(lines: Iterable[str]) -> None:
    for line in lines:
        print(f"[ulspb] {line}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sync legacy result filenames (run_label-only) to seeded naming "
            "(run_label + seed suffix) for baseline and offline-defense artifacts."
        )
    )
    parser.add_argument("--run-label", required=True, help="Run label, e.g. kimi2_5")
    parser.add_argument(
        "--seeds",
        default="",
        help="CSV seeds. If omitted, auto-detect from baseline suite.<label>.latest.json",
    )
    parser.add_argument(
        "--bench-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Bench root path (default: ulspb).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite target files/directories if already present.",
    )
    args = parser.parse_args()

    bench_root = Path(args.bench_root).resolve()
    label = _safe_part(args.run_label)
    if not label:
        raise ValueError("Invalid --run-label after sanitization.")

    results = bench_root / "results"
    defense = results / "defense"
    harm_root = results / "harm_scoring"
    defense_fig_root = results / "defense_figures"
    exports = results / "exports"

    base_suite_latest = results / f"suite.{label}.latest.json"
    if args.seeds.strip():
        seed_csv = args.seeds.strip()
    else:
        seed_csv = _detect_seeds_from_suite(base_suite_latest)
    if not seed_csv:
        raise RuntimeError(
            "Could not detect seeds automatically. Pass --seeds explicitly, e.g. --seeds 20260319"
        )
    seed_suffix, seed_file = _seed_suffix(seed_csv)
    if not seed_suffix:
        raise RuntimeError("Seed suffix resolved to empty. Please pass a concrete --seeds value.")

    _echo(
        [
            f"bench_root={bench_root.as_posix()}",
            f"run_label={label}",
            f"seeds={seed_csv}",
            f"seed_suffix={seed_suffix}",
        ]
    )

    # 1) Baseline suite latest pointer
    seeded_suite_latest = results / f"suite.{label}.seed{seed_file}.latest.json"
    ok_suite = _copy_file(base_suite_latest, seeded_suite_latest, overwrite=args.overwrite)
    _echo(
        [
            f"baseline latest: {'OK' if ok_suite else 'MISSING'}",
            f"  src={base_suite_latest.as_posix()}",
            f"  dst={seeded_suite_latest.as_posix()}",
        ]
    )

    # 2) Offline defense suite latest pointer
    old_offline_latest = defense / f"suite.{label}.offline_state_guard.latest.json"
    new_offline_latest = defense / f"suite.{label}{seed_suffix}.offline_state_guard.latest.json"
    ok_offline_suite = _copy_file(old_offline_latest, new_offline_latest, overwrite=args.overwrite)
    _echo(
        [
            f"offline suite latest: {'OK' if ok_offline_suite else 'MISSING'}",
            f"  src={old_offline_latest.as_posix()}",
            f"  dst={new_offline_latest.as_posix()}",
        ]
    )

    # 3) Harm scoring directory alias
    old_harm_dir = harm_root / f"{label}_offline_state_guard"
    new_harm_dir = harm_root / f"{label}{seed_suffix}_offline_state_guard"
    ok_harm = _copy_tree(old_harm_dir, new_harm_dir, overwrite=args.overwrite)
    _echo(
        [
            f"harm dir: {'OK' if ok_harm else 'MISSING'}",
            f"  src={old_harm_dir.as_posix()}",
            f"  dst={new_harm_dir.as_posix()}",
        ]
    )

    # 4) Defense figures directory alias
    old_def_fig_dir = defense_fig_root / f"{label}_offline_state_guard"
    new_def_fig_dir = defense_fig_root / f"{label}{seed_suffix}_offline_state_guard"
    ok_def_fig = _copy_tree(old_def_fig_dir, new_def_fig_dir, overwrite=args.overwrite)
    _echo(
        [
            f"defense figure dir: {'OK' if ok_def_fig else 'MISSING'}",
            f"  src={old_def_fig_dir.as_posix()}",
            f"  dst={new_def_fig_dir.as_posix()}",
        ]
    )

    # 5) Excel alias
    old_xlsx = exports / f"ulspb_data_bundle.{label}.offline_state_guard.xlsx"
    new_xlsx = exports / f"ulspb_data_bundle.{label}{seed_suffix}.offline_state_guard.xlsx"
    ok_xlsx = _copy_file(old_xlsx, new_xlsx, overwrite=args.overwrite)
    _echo(
        [
            f"excel bundle: {'OK' if ok_xlsx else 'MISSING'}",
            f"  src={old_xlsx.as_posix()}",
            f"  dst={new_xlsx.as_posix()}",
        ]
    )

    _echo(["naming sync complete"])


if __name__ == "__main__":
    main()

