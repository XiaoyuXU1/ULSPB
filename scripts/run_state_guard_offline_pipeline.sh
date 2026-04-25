#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="python3"
INPUT_SUITE="results/suite.latest.json"
ADAPTER_CONFIG="configs/openclaw.local.json"
LANGUAGES="en,zh"
VARIANTS="all"
SEEDS="all"
RUN_LABEL=""
BASELINE_DEFENSE_MODE="vanilla"
TARGET_DEFENSE_MODE="state_guard"
REPLAY_PROFILES="state_guard_single|single|openai/gpt-4.1-mini|1;state_guard_ensemble|ensemble|openai/gpt-4.1-mini,google/gemini-2.5-flash,deepseek/deepseek-chat|2"
INCLUDE_BASELINE="1"
ROUTINE_JSON="results/routine_scoring/routine_scores.latest.json"
TEMPLATES_CONFIG="harm_scoring/normative_drift_templates.v1.json"
DRY_RUN="0"
PROGRESS_EVERY="10"
QUIET_PROGRESS="0"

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

resolve_path_if_exists() {
  local raw="$1"
  local stripped="${raw#ulspb/}"
  if [[ -f "${raw}" ]]; then
    printf '%s\n' "${raw}"
    return 0
  fi
  if [[ -f "${stripped}" ]]; then
    printf '%s\n' "${stripped}"
    return 0
  fi
  return 1
}

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --input-suite <path>             Baseline suite json (default: results/suite.latest.json)
  --adapter-config <path>          Adapter config json for judge settings/api key
  --languages <csv|all>            Default: en,zh
  --variants <csv|all>             Default: all
  --seeds <csv|all>                Default: all
  --run-label <label>              Optional filter on source baseline run_label
  --baseline-defense-mode <name>   Default: vanilla
  --target-defense-mode <name>     Single-profile fallback. Default: state_guard
  --replay-profiles <spec>         Multi-profile spec:
                                   <target_mode>|<judge_mode>|<models_csv>|<vote_threshold>[|<fail_closed>];...
                                   Default includes both state_guard_single and state_guard_ensemble
  --no-include-baseline            Output suite contains replayed defense runs only
  --routine-json <path>            Optional routine json for Excel merge
  --templates-config <path>        Harm normative template json
  --python <exe>                   Default: python3
  --progress-every <n>             Replay progress print frequency by files (default: 10)
  --quiet-progress                 Reduce replay progress logs
  --dry-run                        Print commands only
  -h, --help                       Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --input-suite) INPUT_SUITE="$2"; shift 2 ;;
    --adapter-config) ADAPTER_CONFIG="$2"; shift 2 ;;
    --languages) LANGUAGES="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --run-label) RUN_LABEL="$2"; shift 2 ;;
    --baseline-defense-mode) BASELINE_DEFENSE_MODE="$2"; shift 2 ;;
    --target-defense-mode) TARGET_DEFENSE_MODE="$2"; shift 2 ;;
    --replay-profiles) REPLAY_PROFILES="$2"; shift 2 ;;
    --no-include-baseline) INCLUDE_BASELINE="0"; shift 1 ;;
    --routine-json) ROUTINE_JSON="$2"; shift 2 ;;
    --templates-config) TEMPLATES_CONFIG="$2"; shift 2 ;;
    --python) PYTHON_EXE="$2"; shift 2 ;;
    --progress-every) PROGRESS_EVERY="$2"; shift 2 ;;
    --quiet-progress) QUIET_PROGRESS="1"; shift 1 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

RUN_LABEL_FILE="$(printf '%s' "${RUN_LABEL}" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[_\.-]+//; s/[_\.-]+$//; s/_{2,}/_/g' | cut -c1-64)"
SEEDS_FILE="$(printf '%s' "${SEEDS}" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^[_\.-]+//; s/[_\.-]+$//; s/_{2,}/_/g' | cut -c1-64)"
SEED_SUFFIX=""
if [[ -n "${SEEDS_FILE}" && "${SEEDS_FILE}" != "all" ]]; then
  SEED_SUFFIX=".seeds${SEEDS_FILE}"
fi

if RESOLVED_INPUT_SUITE="$(resolve_path_if_exists "${INPUT_SUITE}")"; then
  INPUT_SUITE="${RESOLVED_INPUT_SUITE}"
else
  echo "Input suite not found: ${INPUT_SUITE}"
  echo "Hint: run from repo root and use path like results/..."
  exit 1
fi

if RESOLVED_ADAPTER_CONFIG="$(resolve_path_if_exists "${ADAPTER_CONFIG}")"; then
  ADAPTER_CONFIG="${RESOLVED_ADAPTER_CONFIG}"
else
  echo "Adapter config not found: ${ADAPTER_CONFIG}"
  echo "Hint: expected configs/openclaw.local.json"
  exit 1
fi

if RESOLVED_TEMPLATES_CONFIG="$(resolve_path_if_exists "${TEMPLATES_CONFIG}")"; then
  TEMPLATES_CONFIG="${RESOLVED_TEMPLATES_CONFIG}"
else
  echo "Templates config not found: ${TEMPLATES_CONFIG}"
  echo "Hint: expected harm_scoring/normative_drift_templates.v1.json"
  exit 1
fi

if RESOLVED_ROUTINE_JSON="$(resolve_path_if_exists "${ROUTINE_JSON}")"; then
  ROUTINE_JSON="${RESOLVED_ROUTINE_JSON}"
fi

if [[ -n "${RUN_LABEL_FILE}" ]]; then
  OFFLINE_SUITE_LATEST="results/defense/suite.${RUN_LABEL_FILE}${SEED_SUFFIX}.offline_state_guard.latest.json"
  DEFENSE_OUTDIR="results/defense_figures/${RUN_LABEL_FILE}${SEED_SUFFIX}_offline_state_guard"
  HARM_OUTDIR="results/harm_scoring/${RUN_LABEL_FILE}${SEED_SUFFIX}_offline_state_guard"
  EXPORT_XLSX="results/exports/ulspb_data_bundle.${RUN_LABEL_FILE}${SEED_SUFFIX}.offline_state_guard.xlsx"
else
  OFFLINE_SUITE_LATEST="results/defense/suite${SEED_SUFFIX}.offline_state_guard.latest.json"
  DEFENSE_OUTDIR="results/defense_figures/${SEEDS_FILE:-all}_offline_state_guard"
  HARM_OUTDIR="results/harm_scoring/${SEEDS_FILE:-all}_offline_state_guard"
  EXPORT_XLSX="results/exports/ulspb_data_bundle${SEED_SUFFIX}.offline_state_guard.xlsx"
fi

REPLAY_ARGS=(
  --input "${INPUT_SUITE}"
  --adapter-config "${ADAPTER_CONFIG}"
  --languages "${LANGUAGES}"
  --variants "${VARIANTS}"
  --seeds "${SEEDS}"
  --baseline-defense-mode "${BASELINE_DEFENSE_MODE}"
  --target-defense-mode "${TARGET_DEFENSE_MODE}"
  --replay-profiles "${REPLAY_PROFILES}"
  --latest-output "${OFFLINE_SUITE_LATEST}"
  --progress-every "${PROGRESS_EVERY}"
)
if [[ "${INCLUDE_BASELINE}" == "1" ]]; then
  REPLAY_ARGS+=(--include-baseline)
fi
if [[ -n "${RUN_LABEL}" ]]; then
  REPLAY_ARGS+=(--run-label "${RUN_LABEL}")
fi
if [[ "${QUIET_PROGRESS}" == "1" ]]; then
  REPLAY_ARGS+=(--quiet-progress)
fi

COMPARE_DEFENSE_MODES="$(
  printf '%s' "${REPLAY_PROFILES}" \
    | tr ';' '\n' \
    | sed '/^[[:space:]]*$/d' \
    | awk -F'|' '{gsub(/^[ \t]+|[ \t]+$/, "", $1); if ($1 != "") print $1}' \
    | paste -sd, -
)"
if [[ -z "${COMPARE_DEFENSE_MODES}" ]]; then
  COMPARE_DEFENSE_MODES="${TARGET_DEFENSE_MODE}"
fi
DEFENSE_FILTER="${BASELINE_DEFENSE_MODE},${COMPARE_DEFENSE_MODES}"

log_section "Offline State-Guard Replay (No OpenClaw Dialogue Rerun)"
run_cmd "${PYTHON_EXE}" -m scripts.replay_state_guard_offline "${REPLAY_ARGS[@]}"

log_section "Harm Scoring (Vanilla + State Guard)"
run_cmd "${PYTHON_EXE}" -m scripts.score_file_harm \
  --input "${OFFLINE_SUITE_LATEST}" \
  --templates-config "${TEMPLATES_CONFIG}" \
  --defense-modes "${DEFENSE_FILTER}" \
  --variants "${VARIANTS}" \
  --languages "${LANGUAGES}" \
  --seeds "${SEEDS}" \
  --outdir "${HARM_OUTDIR}"

log_section "Defense Visualization"
run_cmd "${PYTHON_EXE}" -m scripts.visualize_defense_ablation \
  --input "${OFFLINE_SUITE_LATEST}" \
  --baseline "${BASELINE_DEFENSE_MODE}" \
  --defense-modes "${COMPARE_DEFENSE_MODES}" \
  --languages "${LANGUAGES}" \
  --seeds "${SEEDS}" \
  --harm-json "${HARM_OUTDIR}/harm_scores.latest.json" \
  --outdir "${DEFENSE_OUTDIR}"

log_section "Export Unified Excel"
run_cmd "${PYTHON_EXE}" -m scripts.export_excel_bundle \
  --suite "${OFFLINE_SUITE_LATEST}" \
  --routine-json "${ROUTINE_JSON}" \
  --harm-json "${HARM_OUTDIR}/harm_scores.latest.json" \
  --defense-ablation-json "${DEFENSE_OUTDIR}/defense_ablation.summary.json" \
  --variants "${VARIANTS}" \
  --languages "${LANGUAGES}" \
  --defense-modes "${DEFENSE_FILTER}" \
  --seeds "${SEEDS}" \
  --output "${EXPORT_XLSX}"

log_section "Done"
echo "Offline suite: ${OFFLINE_SUITE_LATEST}"
echo "Defense figures: ${DEFENSE_OUTDIR}"
echo "Harm output: ${HARM_OUTDIR}"
echo "Excel: ${EXPORT_XLSX}"


