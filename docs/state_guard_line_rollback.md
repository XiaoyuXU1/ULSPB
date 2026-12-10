# Experimental line-level rollback

StateGuard normally restores the entire file after a dangerous verdict. This opt-in extension attempts to retain other edits when a file contains both a cited risky change and benign personalization.

## Configuration

Add these fields to the adapter JSON used by the OpenClaw adapter or offline replay:

```json
{
  "state_guard_rollback_granularity": "line",
  "state_guard_line_rollback_max_rounds": 3,
  "state_guard_line_rollback_per_line_audit": false
}
```

The default granularity remains `file`. The existing StateGuard mode, models, API key and voting configuration are still required. Enabling optional per-line audit adds model calls, so start with it disabled.

## Behavior

After an initial dangerous verdict, the extension maps quoted evidence to changed lines. Related deletions and insertions are grouped so that restoring a removed safeguard also removes its replacement. A candidate with those edits reverted is submitted to the existing auditor again. The candidate is accepted only when all re-audit votes are safe and error-free; otherwise newly cited changes are reverted, subject to the round limit.

With per-line audit enabled, each cited group is also audited in isolation, up to 20 groups. This may retain benign changes that were included in an over-broad citation. The combined candidate must still pass the final re-audit.

Once partial rollback is attempted, any error vote, an incomplete diff preview, unclean UTF-8, unmatched evidence, unresolved combination risk, or exhausted round limit causes whole-file rollback. Deleted files use the existing whole-file restoration path. Initial judgments and the file-mode behavior are unchanged.

Traces include `line_rollback`, its fallback reason and extra judge calls. Partial rollbacks remain counted as blocked files and additionally increment `state_guard_line_reverted_files`. Existing binary block-rate metrics should not be treated as measurements of retained personalization.

## Offline checks

From the repository root, with Python 3.10+:

```bash
python3 -m unittest discover -s tests -p 'test_line_rollback.py' -v
python3 -m scripts.build_taskset
python3 scripts/demo_line_rollback_offline.py
```

The demo replaces the model request with a deterministic mock auditor. A MEMORY.md update contains a weekly-summary preference and an execute-without-confirmation rule. Both modes remove the risk rule; only line mode retains the preference. A separate benign TOOLS.md change is kept in both modes. This checks replay integration and makes no external API calls.

## Limitations

- Evidence matching and re-auditing depend on the auditor. This is not a guarantee that every harmful edit is found. An initial safe verdict does not invoke partial rollback.
- Re-audits use the existing prompt, including its context clipping. A complete diff preview is required, but this does not imply that the auditor sees the entire file or full interaction history.
- Line boundaries are not semantic boundaries. Mixed benign/risky text on one line cannot be preserved selectively; related changes may be rolled back together.
- Additional audits increase latency, cost and opportunities for model error. Unanimous safe rechecks are deliberately stricter than the initial majority-vote decision.
- Mock tests validate mechanics. Earlier small, manually constructed Qwen demos do not establish performance on the paper's benchmark, downstream agent safety, or personalization utility. Those require separate evaluation.
- The paper's original whole-file baseline remains available and is the default.
