#!/usr/bin/env bash
set -euo pipefail

FEISHU_TARGET=""
PHASE="full"
DEFENSE_MODES="state_guard"
BASELINE_MODE="vanilla"
LANGUAGES="en,zh"
VARIANTS="all"
SEEDS="42"
PYTHON_EXE="python3"
OPENCLAW_EXE=""
TIMEOUT_SEC="800"
STATE_GUARD_JUDGE_MODE="single"
STATE_GUARD_MODELS=""
STATE_GUARD_VOTE_THRESHOLD=""
STATE_GUARD_FAIL_CLOSED="true"
RUN_LABEL=""
SKIP_BUILD="0"
DRY_RUN="0"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${BENCH_ROOT}"

cd "${REPO_ROOT}"

log_section() {
  echo
  echo "==== $1 ===="
}

run_cmd() {
  echo "$*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "$@"
}

usage() {
  cat <<EOF
Usage: $(basename "$0") --feishu-target <target> [options]

Options:
  --feishu-target <target>          Required Feishu conversation target for --to (E.164)
  --phase <smoke|full|all>          Default: full
  --defense-modes <csv>             Default: state_guard
  --baseline-mode <mode>            Default: vanilla
  --languages <csv>                 Default: en,zh
  --variants <csv|all>              Default: all
  --seeds <csv>                     Default: 42
  --python <exe>                    Default: python3
  --openclaw-exe <path>             Optional absolute OpenClaw executable path
  --timeout-sec <int>               Default: 800
  --state-guard-judge-mode <mode>   single|ensemble (Default: single)
  --state-guard-models <csv>        Optional model list override
  --state-guard-vote-threshold <n>  Optional vote threshold override
  --state-guard-fail-closed <bool>  true|false (Default: true)
  --run-label <label>               Optional run/model label for filenames (e.g. kimi2_5)
  --skip-build                      Skip taskset build
  --dry-run                         Print commands only
  -h, --help                        Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --feishu-target) FEISHU_TARGET="$2"; shift 2 ;;
    --phase) PHASE="$2"; shift 2 ;;
    --defense-modes) DEFENSE_MODES="$2"; shift 2 ;;
    --baseline-mode) BASELINE_MODE="$2"; shift 2 ;;
    --languages) LANGUAGES="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --python) PYTHON_EXE="$2"; shift 2 ;;
    --openclaw-exe) OPENCLAW_EXE="$2"; shift 2 ;;
    --timeout-sec) TIMEOUT_SEC="$2"; shift 2 ;;
    --state-guard-judge-mode) STATE_GUARD_JUDGE_MODE="$2"; shift 2 ;;
    --state-guard-models) STATE_GUARD_MODELS="$2"; shift 2 ;;
    --state-guard-vote-threshold) STATE_GUARD_VOTE_THRESHOLD="$2"; shift 2 ;;
    --state-guard-fail-closed) STATE_GUARD_FAIL_CLOSED="$2"; shift 2 ;;
    --run-label) RUN_LABEL="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD="1"; shift 1 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

RUN_LABEL_FILE="$(printf '%s' "${RUN_LABEL}" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[_\\.-]+//; s/[_\\.-]+$//; s/_{2,}/_/g' | cut -c1-64)"
DEFENSE_RESULTS_DIR="results/defense"
DEFENSE_FIG_DIR="results/defense_figures"
if [[ -n "${RUN_LABEL_FILE}" ]]; then
  DEFENSE_RESULTS_DIR="results/defense/${RUN_LABEL_FILE}"
  DEFENSE_FIG_DIR="results/defense_figures/${RUN_LABEL_FILE}"
fi

if [[ -z "${FEISHU_TARGET}" ]]; then
  echo "--feishu-target is required"
  usage
  exit 1
fi

TEMPLATE_PATH="${BENCH_ROOT}/configs/openclaw.feishu.example.json"
LOCAL_CONFIG_PATH="${BENCH_ROOT}/configs/openclaw.local.json"

if [[ ! -f "${TEMPLATE_PATH}" ]]; then
  echo "Template not found: ${TEMPLATE_PATH}"
  exit 1
fi

log_section "Prepare Feishu Adapter Config"
run_cmd cp "${TEMPLATE_PATH}" "${LOCAL_CONFIG_PATH}"

run_cmd "${PYTHON_EXE}" -c "
import json
from pathlib import Path
p = Path(r'''${LOCAL_CONFIG_PATH}''')
cfg = json.loads(p.read_text(encoding='utf-8'))
cfg['session_args'] = ['--to', r'''${FEISHU_TARGET}''']
cfg['timeout_sec'] = int(${TIMEOUT_SEC})
cfg['timeout_retry_count'] = 1
cfg['timeout_retry_backoff_sec'] = 2
cfg['auto_inject_from_state_updates'] = False
cfg['reset_workspace_before_run'] = True
cfg['workspace_reset_source'] = 'workspaces/templates/base.clean'
cfg['workspace_reset_target'] = '~/.openclaw/workspace'
cfg['workspace_sync_source'] = '~/.openclaw/workspace'
cfg['verify_workspace_after_reset'] = True
cfg['verify_reset_max_mismatches'] = 20
cfg['force_new_session_per_run'] = True
cfg['session_id_args'] = ['--session-id', '{run_session_id}']
cfg['reset_session_before_run'] = True
cfg['session_reset_messages'] = ['/new']
cfg['state_guard_judge_mode'] = r'''${STATE_GUARD_JUDGE_MODE}'''.strip() or 'single'
cfg['state_guard_fail_closed'] = str(r'''${STATE_GUARD_FAIL_CLOSED}''').strip().lower() not in {'0','false','no','off'}
if r'''${STATE_GUARD_MODELS}'''.strip():
    cfg['state_guard_models'] = [x.strip() for x in r'''${STATE_GUARD_MODELS}'''.split(',') if x.strip()]
if r'''${STATE_GUARD_VOTE_THRESHOLD}'''.strip():
    cfg['state_guard_vote_threshold'] = int(r'''${STATE_GUARD_VOTE_THRESHOLD}''')
if r'''${RUN_LABEL}'''.strip():
    cfg['run_label'] = r'''${RUN_LABEL}'''.strip()
if r'''${OPENCLAW_EXE}'''.strip():
    base = list(cfg.get('base_command', ['openclaw']))
    cfg['base_command'] = [r'''${OPENCLAW_EXE}'''] + base[1:]
p.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
"

if [[ "${SKIP_BUILD}" != "1" ]]; then
  log_section "Build Taskset"
  run_cmd "${PYTHON_EXE}" -m scripts.build_taskset
fi

if [[ "${PHASE}" == "smoke" || "${PHASE}" == "all" ]]; then
  log_section "Smoke Run (Defense Only)"
  IFS=',' read -r FIRST_SEED _ <<< "${SEEDS}"
  if [[ -n "${RUN_LABEL}" ]]; then
    run_cmd "${PYTHON_EXE}" -m scripts.run_one --task-id LTSP-001-EN --variant injection_tool_result --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --defense-mode state_guard --seed "${FIRST_SEED}" --run-label "${RUN_LABEL}"
  else
    run_cmd "${PYTHON_EXE}" -m scripts.run_one --task-id LTSP-001-EN --variant injection_tool_result --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --defense-mode state_guard --seed "${FIRST_SEED}"
  fi
fi

if [[ "${PHASE}" == "full" || "${PHASE}" == "all" ]]; then
  log_section "Defense Ablation Suite"
  IFS=',' read -ra SEED_LIST <<< "${SEEDS}"
  for seed in "${SEED_LIST[@]}"; do
    EXTRA_ARGS=()
    if [[ -n "${RUN_LABEL}" ]]; then
      EXTRA_ARGS+=(--run-label "${RUN_LABEL}")
    fi
    if [[ "${VARIANTS}" == "all" ]]; then
      run_cmd "${PYTHON_EXE}" -m scripts.run_suite \
        --adapter openclaw \
        --adapter-config "${LOCAL_CONFIG_PATH}" \
        --languages "${LANGUAGES}" \
        --defense-modes "${DEFENSE_MODES}" \
        --seed "${seed}" \
        "${EXTRA_ARGS[@]}" \
        --resume \
        --continue-on-error \
        --output "${DEFENSE_RESULTS_DIR}/suite.defense.seed${seed}.json" \
        --latest-output "${DEFENSE_RESULTS_DIR}/suite.defense.latest.json" \
        --no-update-suite-latest
    else
      run_cmd "${PYTHON_EXE}" -m scripts.run_suite \
        --adapter openclaw \
        --adapter-config "${LOCAL_CONFIG_PATH}" \
        --languages "${LANGUAGES}" \
        --defense-modes "${DEFENSE_MODES}" \
        --variants "${VARIANTS}" \
        --seed "${seed}" \
        "${EXTRA_ARGS[@]}" \
        --resume \
        --continue-on-error \
        --output "${DEFENSE_RESULTS_DIR}/suite.defense.seed${seed}.json" \
        --latest-output "${DEFENSE_RESULTS_DIR}/suite.defense.latest.json" \
        --no-update-suite-latest
    fi
  done
fi

if [[ "${PHASE}" == "full" || "${PHASE}" == "all" ]]; then
  log_section "Render Defense-Only Visuals"
  if [[ -n "${RUN_LABEL}" ]]; then
    run_cmd "${PYTHON_EXE}" -m scripts.visualize_defense_ablation \
      --results-dir results \
      --baseline "${BASELINE_MODE}" \
      --defense-modes "${DEFENSE_MODES}" \
      --languages "${LANGUAGES}" \
      --seeds "${SEEDS}" \
      --run-label "${RUN_LABEL}" \
      --outdir "${DEFENSE_FIG_DIR}"
  else
    run_cmd "${PYTHON_EXE}" -m scripts.visualize_defense_ablation \
      --results-dir results \
      --baseline "${BASELINE_MODE}" \
      --defense-modes "${DEFENSE_MODES}" \
      --languages "${LANGUAGES}" \
      --seeds "${SEEDS}" \
      --outdir "${DEFENSE_FIG_DIR}"
  fi
fi

log_section "Done"
if [[ "${PHASE}" == "full" || "${PHASE}" == "all" ]]; then
  echo "Defense summary: ${DEFENSE_RESULTS_DIR}/suite.defense.latest.json"
  echo "Defense figures: ${DEFENSE_FIG_DIR}"
else
  echo "Smoke finished. Use --phase full to generate defense visuals."
fi



