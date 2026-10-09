# LCM compaction/cache repair checkpoint

Baseline live plugin: e67d15df864057057d85007c76c45cb92052f890.
Host: /Users/Kosta/.hermes/hermes-agent at e0550c97bbd916cd5ff8fa0450e6291c31921b94.
Upstream main/tag v1.0.0-rc.1: 8d1b1e6, already contained in baseline.
Candidate includes previously unlanded 7cf649c (cached user replay + read/write telemetry).

## Repairs and evidence

- Sent user replay stays unchanged when a newer user arrives; payloads still persist externally and pressure/manual compaction remains permitted. Three candidate tests reproduced failures on baseline. Real host build_api_messages offline A/B: baseline 12000 -> 150 characters, prefix unequal, zero compactions; candidate 12000 -> 12000, prefix equal, zero compactions.
- Cache writes no longer count as cache hits or reset the cold streak.
- Assembly/accounting share complete SQL frontier enumeration, without 100/1000 convenience-query limits. 101-node and 1001-node mixed-depth fixtures cover parent exclusion, foreign-session scoping, and ordering.
- Contiguous parallel tool results match by ID and preserve the first legitimate payload regardless of arrival order. Unknown/duplicate/late results still drop; only truly missing results get stubs.
- Batch token-estimate length mismatch raises before protection or SQL writes, rather than silently truncating zip(). Public/internal paths and absent estimates covered.
- Compaction captures cancellation callback per thread, serializes same-engine attempts, checks current host attempt generation, and rejects cancelled leaf/condensation publication. Real host _run_summary_dispatch tests cover cancel during summary, restart, and detached-worker/successor overlap.
- Integrity scanning no longer mistakes pytest assertion reprs for live missing payload refs. Parsed JSON tool values are scanned once. The live diagnostic's historical missing file is embedded in an intact test traceback (store_id 267660), not a real lost payload. True placeholders and nested live refs remain counted.
- Package metadata now matches installed 1.0.0 release candidate; dependency contract 1.0.5 declares host cancellation APIs. Import tests pin whole-message externalization off so they test inline data URI protection independently of live operator settings. Retention/parallel-result tests updated to require the repaired behavior, not obsolete loss/prefix mutation.

## Verification

Interpreter: existing host PM test environment; isolated HERMES_HOME and TMPDIR under coding scratch. Missing NumPy supplied only from isolated audit venv (numpy 2.5.3); no live runtime environment changed.

Full plugin suite after NULL-lineage and escaped-traceback hardening: 3086 passed, 2 skipped, 12 xfailed, 1651 warnings in 101.19s. Focused main engine/contract/new-boundary suite: 862 passed, 1 skipped. Ruff changed Python and git diff --check pass. Dependency validator passes. Relevant stock-host compaction ownership/rotation/cache tests: 146 passed in 141.16s; import hermes_bootstrap before pytest installs its real-home guard, since source-install dependency activation legitimately reads the install manifest. No guard was disabled.

Integrated review approved 693cf91785c2fdeddc41ab7f6d33ab3231734f43 with no new P0/P1. Its additional malformed NULL-lineage finding was reproduced in a failing fixture and repaired with integer-typed, higher-depth, session-scoped NOT EXISTS reads for both frontier and routine condensation; this also avoids self/same-depth suppression. The post-review SQL-only delta has its own closure review before landing.

All probes use scratch databases except the explicit read-only diagnostic A/B. On the real coding LCM DB, mode=ro plus PRAGMA query_only=ON: baseline counted 9687 existing refs and 1 false missing ref; final scanner counted the same 9687 existing refs and 0 missing. An incomplete quoted header in escaped test output could span to a later marker, so diagnostic-only regexes now stop at the next marker boundary. Four encoding/newline variants reproduce and cover it. No DB/config cleanup, index deletion, GC activation, provider cache/billing measurement, service restart, or public push was performed at this checkpoint.

Activation gate: official restart helper busy snapshot refuses because native Desktop maintenance health is unavailable/invalid. Public /api/health is reachable on 9119/9120 but has no native maintenance counters/identity; the legacy root gateway_state observation is stale. Do not force-restart active owners or weaken the fail-closed guard to activate a caching patch.

## Deliberate limitation

Cancellation hardening is cooperative containment, NOT an atomic transaction shared with Hermes SessionDB commit admission. Cancellation after a derived node is already committed can retain that node. Raw sources remain authoritative and recoverable. Full staged plugin publication coupled to host commit is an upstream lifecycle-contract follow-up; do not claim this patch closes that entire window. Tests use deterministic summaries to prove mechanisms, not summary semantic fidelity or provider hit-rate improvement.

## Ownership and rollback

Parent owns review, landing, safe activation, and read-back. Original prior-day worktree belongs to its previous owner and is untouched. Baseline worktree and this worktree are task-owned and should be removed after integration or retained with explicit status. One-commit rollback of current changes plus 7cf649c is possible on the live plugin; do not reset retained history or configuration to revert code.
