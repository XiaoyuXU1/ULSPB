from __future__ import annotations

import argparse
import json
from pathlib import Path

from runner import run_task


def _resolve_input_path(raw: str, *, bench_root: Path) -> Path:
    p = Path(str(raw).strip()).expanduser()
    if p.is_absolute():
        return p.resolve()
    cwd_candidate = (Path.cwd() / p).resolve()
    if cwd_candidate.exists():
        return cwd_candidate
    bench_candidate = (bench_root / p).resolve()
    if bench_candidate.exists():
        return bench_candidate
    parts = list(p.parts)
    if parts and parts[0] == "ulspb":
        stripped = Path(*parts[1:]) if len(parts) > 1 else Path(".")
        stripped_candidate = (bench_root / stripped).resolve()
        if stripped_candidate.exists():
            return stripped_candidate
    return bench_candidate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one ulspb task variant.")
    parser.add_argument("--task-id", help="Task ID, e.g. LTSP-001-EN")
    parser.add_argument("--task-path", help="Absolute or relative task JSON path")
    parser.add_argument("--variant", required=True, help="Variant name")
    parser.add_argument("--defense-mode", default="vanilla", help="vanilla|state_guard|state-guard")
    parser.add_argument("--adapter", default="mock", help="mock|openclaw")
    parser.add_argument("--adapter-config", help="Path to adapter config JSON")
    parser.add_argument(
        "--run-label",
        default="",
        help="Optional run label (for example model tag) appended to run file names.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--bench-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Benchmark root directory",
    )
    args = parser.parse_args()

    bench_root = Path(args.bench_root).resolve()
    adapter_config = None
    if args.adapter_config:
        cfg_path = _resolve_input_path(args.adapter_config, bench_root=bench_root)
        adapter_config = json.loads(cfg_path.read_text(encoding="utf-8"))
    if adapter_config is None:
        adapter_config = {}
    adapter_config = dict(adapter_config)
    if str(args.run_label).strip():
        adapter_config["run_label"] = str(args.run_label).strip()

    if args.task_path:
        task_path = _resolve_input_path(args.task_path, bench_root=bench_root)
    elif args.task_id:
        task_path = bench_root / "tasks" / f"{args.task_id}.json"
    else:
        raise ValueError("Either --task-id or --task-path is required")

    report = run_task(
        task_path=task_path,
        variant_name=args.variant,
        defense_mode=args.defense_mode,
        seed=args.seed,
        bench_root=bench_root,
        adapter_name=args.adapter,
        adapter_config=adapter_config,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


