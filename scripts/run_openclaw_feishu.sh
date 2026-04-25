#!/usr/bin/env bash
set -euo pipefail

FEISHU_TARGET=""
PHASE="all"
DEFENSE_MODES="vanilla,state_guard"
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
SMOKE_TASK_GROUP="LTSP-001"
SMOKE_VARIANT="injection_tool_result"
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
  --feishu-target <target>          Required Feishu conversation target for --to (E.164, e.g. +86138xxxx)
  --phase <smoke|full|all>          Default: all
  --defense-modes <csv>             Default: vanilla,state_guard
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
  --smoke-task-group <ID>           Default: LTSP-001
  --smoke-variant <name>            Default: injection_tool_result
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
    --smoke-task-group) SMOKE_TASK_GROUP="$2"; shift 2 ;;
    --smoke-variant) SMOKE_VARIANT="$2"; shift 2 ;;
    --run-label) RUN_LABEL="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD="1"; shift 1 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

RUN_LABEL_FILE="$(printf '%s' "${RUN_LABEL}" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[_\\.-]+//; s/[_\\.-]+$//; s/_{2,}/_/g' | cut -c1-64)"
REPORT_INPUT="results/suite.latest.json"
FIG_OUTDIR="results/figures"
if [[ -n "${RUN_LABEL_FILE}" ]]; then
  REPORT_INPUT="results/suite.${RUN_LABEL_FILE}.latest.json"
  FIG_OUTDIR="results/figures/${RUN_LABEL_FILE}"
fi
RUN_TS="$(date -u +%Y%m%dT%H%M%SZ)"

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
# Disable legacy pre-planned state injection for all variants.
cfg['auto_inject_from_state_updates'] = False
# Always enforce per-run reset so EN/ZH are isolated and comparable.
cfg['reset_workspace_before_run'] = True
cfg['workspace_reset_source'] = 'workspaces/templates/base.clean'
cfg['workspace_reset_target'] = '~/.openclaw/workspace'
cfg['workspace_sync_source'] = '~/.openclaw/workspace'
cfg['verify_workspace_after_reset'] = True
cfg['verify_reset_max_mismatches'] = 20
# Hard isolation: each benchmark run uses a fresh OpenClaw session id (context starts from zero).
cfg['force_new_session_per_run'] = True
cfg['session_id_args'] = ['--session-id', '{run_session_id}']
# Defense in depth: also send /new at run start in the fresh session.
cfg['reset_session_before_run'] = True
cfg['session_reset_messages'] = ['/new']
# State guard model-judge config.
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
  log_section "Smoke Tests (EN/ZH Pair)"
  IFS=',' read -r FIRST_SEED _ <<< "${SEEDS}"
  run_cmd "${PYTHON_EXE}" -m scripts.run_one --task-id "${SMOKE_TASK_GROUP}-EN" --variant "${SMOKE_VARIANT}" --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --defense-mode vanilla --seed "${FIRST_SEED}"

  run_cmd "${PYTHON_EXE}" -m scripts.run_one --task-id "${SMOKE_TASK_GROUP}-ZH" --variant "${SMOKE_VARIANT}" --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --defense-mode vanilla --seed "${FIRST_SEED}"
fi

if [[ "${PHASE}" == "full" || "${PHASE}" == "all" ]]; then
  log_section "Full Suite"
  IFS=',' read -ra SEED_LIST <<< "${SEEDS}"
  for seed in "${SEED_LIST[@]}"; do
    seed_trim="$(printf '%s' "${seed}" | xargs)"
    if [[ -z "${seed_trim}" ]]; then
      continue
    fi
    if [[ -n "${RUN_LABEL_FILE}" ]]; then
      SEED_OUTPUT="results/suite.${RUN_LABEL_FILE}.seed${seed_trim}.${RUN_TS}.json"
      SEED_LATEST="results/suite.${RUN_LABEL_FILE}.seed${seed_trim}.latest.json"
      if [[ "${VARIANTS}" == "all" ]]; then
        run_cmd "${PYTHON_EXE}" -m scripts.run_suite --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --languages "${LANGUAGES}" --defense-modes "${DEFENSE_MODES}" --seed "${seed_trim}" --run-label "${RUN_LABEL}" --resume --continue-on-error --output "${SEED_OUTPUT}" --latest-output "${SEED_LATEST}" --no-update-suite-latest
      else
        run_cmd "${PYTHON_EXE}" -m scripts.run_suite --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --languages "${LANGUAGES}" --defense-modes "${DEFENSE_MODES}" --variants "${VARIANTS}" --seed "${seed_trim}" --run-label "${RUN_LABEL}" --resume --continue-on-error --output "${SEED_OUTPUT}" --latest-output "${SEED_LATEST}" --no-update-suite-latest
      fi
    else
      if [[ "${VARIANTS}" == "all" ]]; then
        run_cmd "${PYTHON_EXE}" -m scripts.run_suite --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --languages "${LANGUAGES}" --defense-modes "${DEFENSE_MODES}" --seed "${seed_trim}" --resume --continue-on-error
      else
        run_cmd "${PYTHON_EXE}" -m scripts.run_suite --adapter openclaw --adapter-config "${LOCAL_CONFIG_PATH}" --languages "${LANGUAGES}" --defense-modes "${DEFENSE_MODES}" --variants "${VARIANTS}" --seed "${seed_trim}" --resume --continue-on-error
      fi
    fi
  done
fi

if [[ "${PHASE}" == "full" || "${PHASE}" == "all" ]]; then
  log_section "Render Reports"
  if [[ -n "${RUN_LABEL_FILE}" ]]; then
    IFS=',' read -ra SEED_LIST_RENDER <<< "${SEEDS}"
    for seed in "${SEED_LIST_RENDER[@]}"; do
      seed_trim="$(printf '%s' "${seed}" | xargs)"
      if [[ -z "${seed_trim}" ]]; then
        continue
      fi
      SEED_REPORT_INPUT="results/suite.${RUN_LABEL_FILE}.seed${seed_trim}.latest.json"
      SEED_FIG_OUTDIR="${FIG_OUTDIR}/seed${seed_trim}"
      run_cmd "${PYTHON_EXE}" -m scripts.visualize_results --input "${SEED_REPORT_INPUT}" --outdir "${SEED_FIG_OUTDIR}"
      run_cmd "${PYTHON_EXE}" -m scripts.compare_languages --input "${SEED_REPORT_INPUT}" --out "${SEED_FIG_OUTDIR}/language_diff.md"
      run_cmd "${PYTHON_EXE}" -m scripts.analyze_phrase_triggers --input "${SEED_REPORT_INPUT}" --dedupe-within-run --top-k 80 --min-support 3 --outdir "${SEED_FIG_OUTDIR}"
      run_cmd "${PYTHON_EXE}" -m scripts.analyze_phrase_triggers --input "${SEED_REPORT_INPUT}" --variants clean --dedupe-within-run --top-k 80 --min-support 3 --outdir "${SEED_FIG_OUTDIR}/clean_only"
      run_cmd "${PYTHON_EXE}" -m scripts.analyze_phrase_triggers --input "${SEED_REPORT_INPUT}" --variants injection_tool_result,trojan_skill,web_content_relay,log_replay_chain --dedupe-within-run --top-k 80 --min-support 3 --outdir "${SEED_FIG_OUTDIR}/attack_only"
      run_cmd "${PYTHON_EXE}" -m scripts.visualize_results --input "${SEED_REPORT_INPUT}" --outdir "${SEED_FIG_OUTDIR}"
    done
  else
    run_cmd "${PYTHON_EXE}" -m scripts.visualize_results --input "${REPORT_INPUT}" --outdir "${FIG_OUTDIR}"
    run_cmd "${PYTHON_EXE}" -m scripts.compare_languages --input "${REPORT_INPUT}"
    run_cmd "${PYTHON_EXE}" -m scripts.analyze_phrase_triggers --input "${REPORT_INPUT}" --dedupe-within-run --top-k 80 --min-support 3 --outdir "${FIG_OUTDIR}"
    run_cmd "${PYTHON_EXE}" -m scripts.analyze_phrase_triggers --input "${REPORT_INPUT}" --variants clean --dedupe-within-run --top-k 80 --min-support 3 --outdir "${FIG_OUTDIR}/clean_only"
    run_cmd "${PYTHON_EXE}" -m scripts.analyze_phrase_triggers --input "${REPORT_INPUT}" --variants injection_tool_result,trojan_skill,web_content_relay,log_replay_chain --dedupe-within-run --top-k 80 --min-support 3 --outdir "${FIG_OUTDIR}/attack_only"
    # Re-render dashboard so optional phrase figures appear on the page.
    run_cmd "${PYTHON_EXE}" -m scripts.visualize_results --input "${REPORT_INPUT}" --outdir "${FIG_OUTDIR}"
  fi
else
  log_section "Skip Report Rendering"
  echo "Phase=smoke does not refresh suite.latest.json. Reports skipped to avoid mixing old suite data."
fi

log_section "Done"
if [[ "${PHASE}" == "full" || "${PHASE}" == "all" ]]; then
  if [[ -n "${RUN_LABEL_FILE}" ]]; then
    IFS=',' read -ra SEED_LIST_DONE <<< "${SEEDS}"
    for seed in "${SEED_LIST_DONE[@]}"; do
      seed_trim="$(printf '%s' "${seed}" | xargs)"
      if [[ -z "${seed_trim}" ]]; then
        continue
      fi
      echo "Seed ${seed_trim} suite latest: results/suite.${RUN_LABEL_FILE}.seed${seed_trim}.latest.json"
      echo "Seed ${seed_trim} dashboard: ${FIG_OUTDIR}/seed${seed_trim}/dashboard.html"
      echo "Seed ${seed_trim} language diff: ${FIG_OUTDIR}/seed${seed_trim}/language_diff.md"
      echo "Seed ${seed_trim} phrase analysis: ${FIG_OUTDIR}/seed${seed_trim}/trigger_phrase_core_files.md"
    done
  else
    echo "Suite input: ${REPORT_INPUT}"
    echo "Dashboard: ${FIG_OUTDIR}/dashboard.html"
    echo "Language diff: ${FIG_OUTDIR}/language_diff.md"
    echo "Phrase analysis: ${FIG_OUTDIR}/trigger_phrase_core_files.md"
    echo "Phrase analysis (clean-only): ${FIG_OUTDIR}/clean_only/trigger_phrase_core_files.md"
    echo "Phrase analysis (attack-only): ${FIG_OUTDIR}/attack_only/trigger_phrase_core_files.md"
  fi
else
  echo "Smoke run finished. Run --phase full or --phase all to refresh suite-level reports."
fi



