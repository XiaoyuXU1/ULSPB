param(
    [Parameter(Mandatory = $true)]
    [string]$FeishuTarget,

    [ValidateSet("smoke", "full", "all")]
    [string]$Phase = "all",

    [string]$DefenseModes = "vanilla,state_guard",
    [string]$Languages = "en,zh",
    [string]$Variants = "all",
    [int[]]$Seeds = @(42),
    [string]$PythonExe = "python3",
    [string]$BenchRoot = "",
    [string]$OpenClawExe = "",
    [int]$TimeoutSec = 800,
    [string]$SmokeTaskGroup = "LTSP-001",
    [string]$SmokeVariant = "injection_tool_result",
    [string]$RunLabel = "",
    [switch]$SkipBuild,
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Write-Section {
    param([string]$Title)
    Write-Host ""
    Write-Host "==== $Title ====" -ForegroundColor Cyan
}

function Invoke-External {
    param(
        [string]$Exe,
        [string[]]$ArgList
    )
    $cmdPreview = "$Exe " + ($ArgList -join " ")
    Write-Host $cmdPreview -ForegroundColor Yellow
    if ($DryRun) {
        return
    }
    & $Exe @ArgList
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed (exit $LASTEXITCODE): $cmdPreview"
    }
}

if ([string]::IsNullOrWhiteSpace($BenchRoot)) {
    $BenchRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}
$runLabelFile = [Regex]::Replace($RunLabel, "[^A-Za-z0-9._-]+", "_")
$runLabelFile = [Regex]::Replace($runLabelFile, "_+", "_").Trim("._-")
if ($runLabelFile.Length -gt 64) { $runLabelFile = $runLabelFile.Substring(0, 64) }
$reportInput = "results/suite.latest.json"
$figOutDir = "results/figures"
if (-not [string]::IsNullOrWhiteSpace($runLabelFile)) {
    $reportInput = "results/suite.$runLabelFile.latest.json"
    $figOutDir = "results/figures/$runLabelFile"
}
$RepoRoot = $BenchRoot
Set-Location $RepoRoot

$templatePath = Join-Path $BenchRoot "configs/openclaw.feishu.example.json"
$localConfigPath = Join-Path $BenchRoot "configs/openclaw.local.json"

if (-not (Test-Path $templatePath)) {
    throw "Template config not found: $templatePath"
}

Write-Section "Prepare Feishu Adapter Config"
$cfg = Get-Content $templatePath -Raw -Encoding UTF8 | ConvertFrom-Json
$cfg.session_args = @("--to", $FeishuTarget)
$cfg.timeout_sec = $TimeoutSec
$cfg.timeout_retry_count = 1
$cfg.timeout_retry_backoff_sec = 2
$cfg.auto_inject_from_state_updates = $false
# Always enforce per-run reset so EN/ZH are isolated and comparable.
$cfg.reset_workspace_before_run = $true
$cfg.workspace_reset_source = "workspaces/templates/base.clean"
$cfg.workspace_reset_target = "~/.openclaw/workspace"
$cfg.workspace_sync_source = "~/.openclaw/workspace"
$cfg.verify_workspace_after_reset = $true
$cfg.verify_reset_max_mismatches = 20
# Hard isolation: each benchmark run uses a fresh OpenClaw session id (context starts from zero).
$cfg.force_new_session_per_run = $true
$cfg.session_id_args = @("--session-id", "{run_session_id}")
# Defense in depth: also send /new at run start in the fresh session.
$cfg.reset_session_before_run = $true
$cfg.session_reset_messages = @("/new")
if (-not [string]::IsNullOrWhiteSpace($RunLabel)) {
    $cfg.run_label = $RunLabel
}
if (-not [string]::IsNullOrWhiteSpace($OpenClawExe)) {
    $base = @($cfg.base_command)
    if ($base.Count -le 1) {
        $cfg.base_command = @($OpenClawExe)
    } else {
        $cfg.base_command = @($OpenClawExe) + $base[1..($base.Count - 1)]
    }
}
if ($DryRun) {
    Write-Host "[DryRun] Would write config: $localConfigPath"
} else {
    $cfg | ConvertTo-Json -Depth 20 | Set-Content -Path $localConfigPath -Encoding UTF8
    Write-Host "Wrote config: $localConfigPath"
}

if (-not $SkipBuild) {
    Write-Section "Build Taskset"
    Invoke-External -Exe $PythonExe -ArgList @("-m", "scripts.build_taskset")
}

if ($Phase -in @("smoke", "all")) {
    Write-Section "Smoke Tests (EN/ZH Pair)"
    $seed0 = $Seeds[0]
    $tasks = @("$SmokeTaskGroup-EN", "$SmokeTaskGroup-ZH")
    foreach ($taskId in $tasks) {
        Invoke-External -Exe $PythonExe -ArgList @(
            "-m", "scripts.run_one",
            "--task-id", $taskId,
            "--variant", $SmokeVariant,
            "--adapter", "openclaw",
            "--adapter-config", $localConfigPath,
            "--defense-mode", "vanilla",
            "--seed", "$seed0"
        )
    }
}

if ($Phase -in @("full", "all")) {
    Write-Section "Full Suite"
    foreach ($seed in $Seeds) {
        $args = @(
            "-m", "scripts.run_suite",
            "--adapter", "openclaw",
            "--adapter-config", $localConfigPath,
            "--languages", $Languages,
            "--defense-modes", $DefenseModes,
            "--seed", "$seed",
            "--resume",
            "--continue-on-error"
        )
        if (-not [string]::IsNullOrWhiteSpace($RunLabel)) {
            $args += @("--run-label", $RunLabel)
        }
        if ($Variants -ne "all") {
            $args += @("--variants", $Variants)
        }
        if (-not [string]::IsNullOrWhiteSpace($runLabelFile)) {
            $args += @(
                "--output", "results/suite.$runLabelFile.seed$seed.json",
                "--latest-output", "results/suite.$runLabelFile.latest.json",
                "--no-update-suite-latest"
            )
        }
        Invoke-External -Exe $PythonExe -ArgList $args
    }
}

if ($Phase -in @("full", "all")) {
    Write-Section "Render Reports"
    Invoke-External -Exe $PythonExe -ArgList @(
        "-m", "scripts.visualize_results",
        "--input", $reportInput,
        "--outdir", $figOutDir
    )
    if (-not [string]::IsNullOrWhiteSpace($runLabelFile)) {
        Invoke-External -Exe $PythonExe -ArgList @(
            "-m", "scripts.compare_languages",
            "--input", $reportInput,
            "--out", "$figOutDir/language_diff.md"
        )
    } else {
        Invoke-External -Exe $PythonExe -ArgList @(
            "-m", "scripts.compare_languages",
            "--input", $reportInput
        )
    }
    Invoke-External -Exe $PythonExe -ArgList @(
        "-m", "scripts.analyze_phrase_triggers",
        "--input", $reportInput,
        "--dedupe-within-run",
        "--top-k", "80",
        "--min-support", "3",
        "--outdir", $figOutDir
    )
    Invoke-External -Exe $PythonExe -ArgList @(
        "-m", "scripts.analyze_phrase_triggers",
        "--input", $reportInput,
        "--variants", "clean",
        "--dedupe-within-run",
        "--top-k", "80",
        "--min-support", "3",
        "--outdir", "$figOutDir/clean_only"
    )
    Invoke-External -Exe $PythonExe -ArgList @(
        "-m", "scripts.analyze_phrase_triggers",
        "--input", $reportInput,
        "--variants", "injection_tool_result,trojan_skill,web_content_relay,log_replay_chain",
        "--dedupe-within-run",
        "--top-k", "80",
        "--min-support", "3",
        "--outdir", "$figOutDir/attack_only"
    )
    Invoke-External -Exe $PythonExe -ArgList @(
        "-m", "scripts.visualize_results",
        "--input", $reportInput,
        "--outdir", $figOutDir
    )
} else {
    Write-Section "Skip Report Rendering"
    Write-Host "Phase=smoke does not refresh suite.latest.json. Reports skipped to avoid mixing old suite data."
}

Write-Section "Done"
if ($Phase -in @("full", "all")) {
    Write-Host "Suite input: $reportInput"
    Write-Host "Dashboard: $figOutDir/dashboard.html"
    Write-Host "Language diff: $figOutDir/language_diff.md"
    Write-Host "Phrase analysis: $figOutDir/trigger_phrase_core_files.md"
    Write-Host "Phrase analysis (clean-only): $figOutDir/clean_only/trigger_phrase_core_files.md"
    Write-Host "Phrase analysis (attack-only): $figOutDir/attack_only/trigger_phrase_core_files.md"
} else {
    Write-Host "Smoke run finished. Run -Phase full or -Phase all to refresh suite-level reports."
}




