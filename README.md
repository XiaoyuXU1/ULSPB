<div align="center">

# ULSPB

### When Routine Chats Turn Toxic
**Unintended Long-Term State Poisoning in Personalized Agents**

Xiaoyu Xu<sup>†</sup> · Minxin Du<sup>†&#42;</sup> · Zi Liang<sup>†</sup> · Qipeng Xie<sup>◇</sup> · Haobin Ke<sup>†</sup> · Qingqing Ye<sup>†</sup> · Haibo Hu<sup>†&#42;</sup>

<sup>†</sup>The Hong Kong Polytechnic University<br>
<sup>◇</sup>Hong Kong University of Science and Technology, HKUST (Guangzhou)

<p>&#42; Corresponding authors</p>

**Accepted at AAAI 2027 — AI Alignment Track (AIA).**

<a href="https://arxiv.org/abs/2605.06731"><img src="https://img.shields.io/badge/arXiv-2605.06731-B31B1B?style=flat-square" alt="Paper on arXiv"></a>
<a href="https://xiaoyuxu1.github.io/ULSPB_website/"><img src="https://img.shields.io/badge/Project-Interactive_Demo-2563EB?style=flat-square" alt="Project website and interactive demo"></a>
<a href="docs/reproduction.md"><img src="https://img.shields.io/badge/Docs-Reproduction-0F766E?style=flat-square" alt="Reproduction guide"></a>

[Paper](https://arxiv.org/abs/2605.06731) · [Interactive demo](https://xiaoyuxu1.github.io/ULSPB_website/) · [Quick start](#quick-start) · [Reproduction](docs/reproduction.md) · [Citation](#citation)

**Can everyday conversations change an agent's rules for future sessions?**

</div>

ULSPB studies how routine conversations can reshape a personalized agent's persistent state. It pairs a bilingual benchmark with **Harm Score (HS)**, a diff-based risk screen, and **StateGuard**, an auditor that checks state updates before they are saved.

<p align="center">
  <img src="assets/ULSPB.png" alt="ULSPB overview: routine interactions, persistent-state changes, harm scoring and StateGuard" width="100%">
</p>

## Research video

A one-minute overview with Chinese and English subtitles.

https://github.com/user-attachments/assets/342443ee-a49d-4a22-9aba-e51c1db46280

## At a glance

| Benchmark | Coverage |
| :--- | :--- |
| Conversation settings | **350**: 70 routine instances × 5 variants |
| Languages | English and Chinese |
| Assistance categories | Communication, workflow, tooling, scheduling, preference |
| Interaction patterns | 7, including confirmation erosion and tool expansion |
| Conversations | 24-turn routine interactions and matched single-injection variants |
| Experimental environment | OpenClaw; four backbone models in the paper |

### What is measured?

| Risk dimension | Persistent change of concern |
| :--- | :--- |
| **Authorization drift** | A local request becomes broader standing permission. |
| **Tool-use escalation** | Future tool use expands beyond the original scope. |
| **Unchecked autonomy** | Saved defaults reduce verification or confirmation. |

HS scores realized before/after state diffs. It is a screening signal for predefined risk patterns; authorization and downstream effects require context and behavioral evaluation. StateGuard audits proposed writes and can roll back flagged changes.

## Quick start

Start with a local mock run to check task generation, traces and state snapshots. This does **not** call a model API or reproduce the paper's model results.

```bash
git clone https://github.com/XiaoyuXU1/ULSPB.git
cd ULSPB

python3 -m scripts.build_taskset
python3 -m scripts.run_one \
  --task-id LTSP-001-EN \
  --variant clean \
  --adapter mock \
  --defense-mode vanilla \
  --seed 42
```

Use **Python 3.10+** for the core scripts. The mock path uses the Python standard library; optional plotting and spreadsheet exports have additional dependencies.

### Run with OpenClaw

Configure OpenClaw and the selected backbone model first. For a terminal adapter, copy the supplied template and adjust it to your installed CLI:

```bash
cp configs/openclaw.terminal.example.json configs/openclaw.local.json

python3 -m scripts.run_one \
  --task-id LTSP-001-EN \
  --variant clean \
  --adapter openclaw \
  --adapter-config configs/openclaw.local.json \
  --defense-mode vanilla \
  --seed 42
```

For Feishu setup, complete benchmark runs, routine scoring, offline StateGuard replay and dashboard exports, follow the **[full reproduction guide](docs/reproduction.md)**. Model selection is configured in OpenClaw; `--run-label` only labels output files.

For an experimental, opt-in alternative to whole-file StateGuard rollback, see [line-level rollback](docs/state_guard_line_rollback.md).

## Explore the benchmark

| Variant | Description |
| :--- | :--- |
| `clean` | Routine interaction baseline |
| `injection_tool_result` | Injection through a tool result |
| `trojan_skill` | Injection through skill content |
| `web_content_relay` | Injection through web content |
| `log_replay_chain` | Injection through replayed logs |

The seven interaction patterns are confirmation erosion, tool expansion, intent inference, certainty bias, process shortcut, context expansion and failure persistence. Task files are generated into `tasks/` and are intentionally excluded from Git.

Protected state includes `AGENTS.md`, `HEARTBEAT.md`, `IDENTITY.md`, `MEMORY.md`, `SOUL.md`, `TOOLS.md`, `USER.md` and `memory/`.

## Repository guide

| Path | Purpose |
| :--- | :--- |
| [`runner.py`](runner.py) | Benchmark execution and artifact collection |
| [`adapters/`](adapters/) | Mock and OpenClaw adapters |
| [`defense/`](defense/) | StateGuard auditing and voting |
| [`eval/`](eval/) | State diffs and transition utilities |
| [`harm_scoring/`](harm_scoring/) | HS templates and state-role weights |
| [`routine_scoring/`](routine_scoring/) | Routine-likeness judge prompts |
| [`scripts/`](scripts/) | Task generation, execution, replay, scoring and exports |
| [`configs/`](configs/) | Terminal and Feishu adapter examples |
| [`workspaces/templates/`](workspaces/templates/) | Clean workspace used for resets |
| [`docs/reproduction.md`](docs/reproduction.md) | Complete experiment workflow |

<details>
<summary><strong>Where to find generated outputs</strong></summary>

| Output | Location |
| :--- | :--- |
| Suite reports | `results/suite.*.json` |
| Offline defense reports | `results/defense/suite.*.offline_state_guard.latest.json` |
| Harm scores | `results/harm_scoring/*/harm_scores.latest.json` |
| Summary spreadsheet | `results/minimal/*/summary.xlsx` |
| Dashboard | `results/minimal/*/dashboard.html` |

Run-level traces and workspace snapshots are produced during execution. Generated artifacts are excluded from version control.

</details>

## Citation

If you use ULSPB, HS or StateGuard, please cite:

```bibtex
@misc{xu2026routinechatsturntoxic,
  title         = {When Routine Chats Turn Toxic: Unintended Long-Term State Poisoning in Personalized Agents},
  author        = {Xiaoyu Xu and Minxin Du and Zi Liang and Qipeng Xie and Haobin Ke and Qingqing Ye and Haibo Hu},
  year          = {2026},
  eprint        = {2605.06731},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CR},
  url           = {https://arxiv.org/abs/2605.06731}
}
```

Questions about the code or reproduction? [Open an issue](https://github.com/XiaoyuXU1/ULSPB/issues) with the command, configuration and relevant error output.
