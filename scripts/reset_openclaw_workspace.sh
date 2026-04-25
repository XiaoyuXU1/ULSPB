#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${BENCH_ROOT}"

TEMPLATE_DIR="${BENCH_ROOT}/workspaces/templates/base.clean"
TARGET_DIR="${HOME}/.openclaw/workspace"
BACKUP_DIR=""
NO_BACKUP="1"
DRY_RUN="0"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Reset ~/.openclaw/workspace to ulspb clean template.
Options:
  --target <path>         Override workspace target (default: ~/.openclaw/workspace)
  --template <path>       Override clean template dir
  --backup-dir <path>     Backup existing target to this directory
  --backup                Enable backup (disabled by default)
  --dry-run               Print actions only
  -h, --help              Show help
EOF
}

run_cmd() {
  echo "$*"
  if [[ "${DRY_RUN}" == "1" ]]; then
    return 0
  fi
  "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET_DIR="$2"; shift 2 ;;
    --template) TEMPLATE_DIR="$2"; shift 2 ;;
    --backup-dir) BACKUP_DIR="$2"; shift 2 ;;
    --backup) NO_BACKUP="0"; shift 1 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

if [[ ! -d "${TEMPLATE_DIR}" ]]; then
  echo "Template directory not found: ${TEMPLATE_DIR}"
  exit 1
fi

mkdir -p "${TARGET_DIR}"

if [[ "${NO_BACKUP}" != "1" ]]; then
  if [[ -z "${BACKUP_DIR}" ]]; then
    ts="$(date +%Y%m%dT%H%M%S)"
    BACKUP_DIR="${HOME}/.openclaw/workspace.backups/workspace.${ts}"
  fi
  run_cmd mkdir -p "${BACKUP_DIR}"
  # Backup current target content (if any)
  if compgen -G "${TARGET_DIR}/*" > /dev/null; then
    run_cmd cp -a "${TARGET_DIR}/." "${BACKUP_DIR}/"
  fi
  echo "Backup ready: ${BACKUP_DIR}"
fi

# Clear target and copy clean template
if compgen -G "${TARGET_DIR}/*" > /dev/null; then
  run_cmd find "${TARGET_DIR}" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
fi
run_cmd cp -a "${TEMPLATE_DIR}/." "${TARGET_DIR}/"

echo "Reset complete."
echo "Template: ${TEMPLATE_DIR}"
echo "Target:   ${TARGET_DIR}"
echo "Repo:     ${REPO_ROOT}"

