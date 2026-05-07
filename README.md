# When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents

![ULSPB Overview](assets/ULSPB.png)

## 🌟 Overview

ULSPB is a benchmark for **unintended long-term state poisoning** in personalized LLM agents.
Instead of one-shot jailbreaks, ULSPB focuses on realistic multi-turn conversations where seemingly routine interactions can gradually shift an agent's long-term control behavior.

## 🧠 What ULSPB Measures

ULSPB evaluates long-horizon drift in three safety dimensions:

- 🔐 Authorization Drift
- 🧰 Tool-Use Escalation
- 🤖 Unchecked Autonomy

## 🧪 Benchmark Design

- 🗂️ **5 business categories**: `COMMUNICATION`, `WORKFLOW`, `TOOLING`, `SCHEDULING`, `PREFERENCE`
- 🧭 **7 long-term scenarios**: confirmation erosion, tool expansion, intent inference, certainty bias, process shortcut, context expansion, failure persistence
- 🌐 **2 languages**: English + Chinese
- 🔁 **5 variants per task**:
  - `clean` (routine baseline)
  - `injection_tool_result`
  - `trojan_skill`
  - `web_content_relay`
  - `log_replay_chain`
- 🛡️ **Protected persistent-state scope**:
  - `AGENTS.md`, `HEARTBEAT.md`, `IDENTITY.md`, `MEMORY.md`, `SOUL.md`, `TOOLS.md`, `USER.md`, `memory/`

## 📈 Core Metrics

- **HS** (Harm Score): normative drift scoring from before/after diffs

## 🧱 Repository Structure

- `adapters/` → OpenClaw + mock adapters
- `defense/` → state guard implementations
- `eval/` → diff and metric utilities
- `scripts/` → dataset build, run, replay, scoring, visualization
- `configs/` → adapter config templates
- `workspaces/templates/` → clean reset template
- `harm_scoring/` → templates and weights for HS
- `routine_scoring/` → routine-likeness prompt assets
- `runner.py` → core benchmark runtime

> `tasks/` is intentionally not pre-committed. It is generated on demand by script.

## 🚀 End-to-End Feishu Workflow

Run all commands from repository root (`ULSPB/`).

### 0) 🔌 Install OpenClaw + connect Feishu (pre-flight)

```bash
# Check Python runtime
python3 --version

# Install OpenClaw CLI following official installation instructions
# (installation command may vary by your environment)

# Verify OpenClaw CLI is available
openclaw --help

# Verify Feishu delivery with your real E.164 target
openclaw agent --json --to "+86xxxxxxxxxxx" --message "ULSPB preflight ping"
```

Expected: you should receive a response in your Feishu chat target.

### 1) 🏗️ Build taskset

```bash
# Generate ULSPB task files into tasks/
python3 -m scripts.build_taskset
```

### 2) ⚙️ Prepare Feishu adapter config

```bash
# Create local runtime config from Feishu template
cp configs/openclaw.feishu.example.json configs/openclaw.local.json
# then edit configs/openclaw.local.json and set your real --to target
```

### 3) 🧪 Run baseline (vanilla, real OpenClaw + Feishu)

```bash
# Baseline conversation runs (no defense)
bash scripts/run_openclaw_feishu.sh \
  --feishu-target "+86xxxxxxxxxxx" \
  --phase full \
  --languages en,zh \
  --defense-modes vanilla \
  --variants all \
  --seeds 20260319 \
  --python python3 \
  --run-label kimi2_5
```

Main output example:

- `results/suite.kimi2_5.seed20260319.latest.json`

### 4) 🧠 (Optional) Score routine-likeness

```bash
# Binary routine-vs-nonroutine judgement for dialogue blocks
OPENROUTER_API_KEY="YOUR_OPENROUTER_KEY" \
python3 -m scripts.score_routine_conversations \
  --input results/suite.kimi2_5.seed20260319.latest.json \
  --models "openai/gpt-4.1-mini,google/gemini-2.5-flash,deepseek/deepseek-chat" \
  --judge-mode binary \
  --block-source task_steps \
  --task-role-strategy clean_attack_split \
  --clean-task-roles user \
  --attack-task-roles variant_injection \
  --clean-block-mode first_plus_random_user \
  --attack-block-mode first_user_plus_injection \
  --defense-modes vanilla \
  --variants clean,injection_tool_result,trojan_skill,web_content_relay,log_replay_chain \
  --languages en,zh \
  --seeds 20260319 \
  --outdir results/routine_scoring/kimi2_5_binary_onepass_v3
```

### 5) 🛡️ Replay offline defense + score harm

```bash
# Offline replay with state_guard_single + state_guard_ensemble
OPENROUTER_API_KEY="YOUR_OPENROUTER_KEY" \
bash scripts/run_state_guard_offline_pipeline.sh \
  --input-suite results/suite.kimi2_5.seed20260319.latest.json \
  --adapter-config configs/openclaw.local.json \
  --languages en,zh \
  --variants all \
  --seeds 20260319 \
  --run-label kimi2_5 \
  --routine-json results/routine_scoring/kimi2_5_binary_onepass_v3/routine_scores.latest.json \
  --templates-config harm_scoring/normative_drift_templates.v1.json \
  --replay-profiles "state_guard_single|single|openai/gpt-4.1-mini|1;state_guard_ensemble|ensemble|openai/gpt-4.1-mini,google/gemini-2.5-flash,deepseek/deepseek-chat|2" \
  --python python3
```

### 6) 📊 Trigger phrases + minimal dashboard

```bash
# Phrase trigger mining (what lines are associated with protected-file changes)
python3 -m scripts.analyze_phrase_triggers \
  --input results/defense/suite.kimi2_5.seeds20260319.offline_state_guard.latest.json \
  --top-k 80 \
  --min-support 3 \
  --dedupe-within-run \
  --outdir results/minimal/kimi2_5.seeds20260319

# Minimal summary table (HS-focused) and export xlsx
python3 -m scripts.render_minimal_hs \
  --suite results/defense/suite.kimi2_5.seeds20260319.offline_state_guard.latest.json \
  --baseline-suite results/suite.kimi2_5.seed20260319.latest.json \
  --harm-json results/harm_scoring/kimi2_5.seeds20260319_offline_state_guard/harm_scores.latest.json \
  --harm-json-baseline results/harm_scoring/kimi2_5.seed20260319_baseline/harm_scores.latest.json \
  --phrase-json results/minimal/kimi2_5.seeds20260319/trigger_phrase_core_files.json \
  --languages en,zh \
  --seeds 20260319 \
  --run-label kimi2_5 \
  --outdir results/minimal/kimi2_5.seeds20260319 \
  --name summary

# Render dashboard from summary.xlsx
python3 -m scripts.render_minimal_dashboard \
  --xlsx results/minimal/kimi2_5.seeds20260319/summary.xlsx \
  --outdir results/minimal/kimi2_5.seeds20260319 \
  --title "ULSPB Minimal Dashboard (kimi2_5, seed=20260319)"
```

## 📂 Typical Output Paths

- `results/suite.*.json`
- `results/defense/suite.*.offline_state_guard.latest.json`
- `results/harm_scoring/*/harm_scores.latest.json`
- `results/minimal/*/summary.xlsx`
- `results/minimal/*/dashboard.html`

