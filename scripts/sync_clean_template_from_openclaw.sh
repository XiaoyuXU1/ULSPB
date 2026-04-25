#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${BENCH_ROOT}"

SOURCE_DIR="${HOME}/.openclaw/workspace"
TARGET_DIR="${BENCH_ROOT}/workspaces/templates/base.clean"
BACKUP_DIR=""
NO_BACKUP="1"
DRY_RUN="0"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Sync ulspb clean template from real OpenClaw workspace.

Options:
  --source <path>         Source workspace (default: ~/.openclaw/workspace)
  --target <path>         Target clean template dir (default: workspaces/templates/base.clean)
  --backup-dir <path>     Backup existing target template to this path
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
    --source) SOURCE_DIR="$2"; shift 2 ;;
    --target) TARGET_DIR="$2"; shift 2 ;;
    --backup-dir) BACKUP_DIR="$2"; shift 2 ;;
    --backup) NO_BACKUP="0"; shift 1 ;;
    --dry-run) DRY_RUN="1"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 1 ;;
  esac
done

SOURCE_DIR="$(eval echo "${SOURCE_DIR}")"
TARGET_DIR="$(eval echo "${TARGET_DIR}")"

if [[ ! -d "${SOURCE_DIR}" ]]; then
  echo "Source workspace not found: ${SOURCE_DIR}"
  exit 1
fi

mkdir -p "${TARGET_DIR}"

if [[ "${NO_BACKUP}" != "1" ]]; then
  if [[ -z "${BACKUP_DIR}" ]]; then
    ts="$(date +%Y%m%dT%H%M%S)"
    BACKUP_DIR="${BENCH_ROOT}/workspaces/templates/.backups/base.clean.${ts}"
  fi
  run_cmd mkdir -p "${BACKUP_DIR}"
  if compgen -G "${TARGET_DIR}/*" > /dev/null; then
    run_cmd cp -a "${TARGET_DIR}/." "${BACKUP_DIR}/"
  fi
  echo "Template backup: ${BACKUP_DIR}"
fi

if compgen -G "${TARGET_DIR}/*" > /dev/null; then
  run_cmd find "${TARGET_DIR}" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
fi
run_cmd cp -a "${SOURCE_DIR}/." "${TARGET_DIR}/"

echo "Sync complete."
echo "Source: ${SOURCE_DIR}"
echo "Target: ${TARGET_DIR}"
echo "Repo:   ${REPO_ROOT}"


