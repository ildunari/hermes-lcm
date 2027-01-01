# Changelog

This repo also publishes GitHub Releases. This file is the repo-root release surface for operators who want the recent release arc without leaving the checkout.

## Unreleased

### Added

- Threshold full sweep budget is configurable: `threshold_full_sweep_max_passes`
  (default 12) and `threshold_full_sweep_max_seconds` (default 120) replace the
  hardcoded caps. `threshold_full_sweep_parallelism` (default 1) summarizes
  upcoming leaf chunks concurrently while still persisting nodes oldest-first,
  and `threshold_full_sweep_target_tokens` (default 0, off) stops leaf passes
  once the estimated prompt reaches a target instead of draining the whole raw
  prefix. `lcm_status` and sweep telemetry report the live values. Prefetch
  workers are daemon threads that inherit the host's auxiliary progress hook,
  stream deadline (capped at the sweep deadline) and explicit-cancel check;
  closing the sweep cancels queued work and stops running calls at their next
  streamed chunk. Parallelism is forced to 1 on the openai-codex summary route,
  whose shared client cannot carry concurrent calls safely.

### Fixed

- One message the host changed no longer makes LCM store its neighbours again.
  The host message ID check used to look for a single point where the chat
  resumes, so a background-results request saved without the host's note, or an
  image result saved as text, hid the IDs of everything around it. Each message
  is now judged on its own: it is skipped when a row with the same host ID
  provably holds the same content, wherever that row is, and stored otherwise.
  The changed message itself is stored once. Two engines on one chat see each
  other's rows. Summaries cite a message by its ID, in chat order, and the
  compaction frontier never passes the row of a message still in the chat.
- A resumed chat (gateway restart, nightly update or scale-to-zero eviction of
  a compacted chat) is no longer stored again when the store already holds
  copies from earlier resumes. The ordered replay walk verified the replay
  through the durable end, but a final check compared each earlier copy over
  the full replay length, ran into the next copy and rejected the match, so
  every resume appended another copy (~50% duplicate chat rows since Dec 8).
  Host prune stubs (`— full result: <home>/cache/pruned/<file>`) now match by
  the archived bytes they name. Repeated genuine turns, unanswered trailing
  requests, edited results and conflicting host timestamps are still stored.
- Ignored-message log lines no longer include message excerpts (upstream 6d5b946).
- Hide `lcm_retrieve` and `lcm_query_state` from both tool exposure paths when adaptive retrieval or assertions, respectively, are disabled.
- A deadline-bound summary call (threshold full sweep leaf, condensation and
  every L1/L2 fallback route) is no longer started with less than
  `threshold_full_sweep_min_call_seconds` (default 30) left. The sweep stops
  cleanly with `time_budget_exhausted` instead of sending a request that times
  out, stores a degraded L3 summary and can get the provider marked unhealthy.
- Build the synthetic PEM redaction fixture at runtime so Hermes plugin security scanning no longer reports an embedded private key.
- Declare the three registered hooks in plugin.yaml while retaining the 15 public context-engine tool schemas in the manifest.
- A newest user turn that cannot fit the provider budget by itself now makes
  `compress()` raise `OversizedTurnError` (`code="lcm_input_too_large"`,
  importable from `hermes_lcm.errors`) instead of returning the over-budget
  context unchanged. Budget, per the recorded design decision:
  `context_length - max(reserve_tokens_floor, 16000)`, then
  `min(..., max_assembly_tokens)` when that cap is set; a turn is refused when
  it needs strictly more. If the margin leaves no budget (windows of 16K or
  less, or a reserve at/above the window), the configuration is reported as
  invalid and the guard checks against the whole window instead, pricing the
  same overhead (approved by Kosta). Only an unknown window disables it. The
  text is stored byte-exact and never truncated; the error carries the token
  counts, budget and overage, and `lcm_status.oversized_turn` holds them until
  the next `compress()` call (an empty call included) or the next provider
  response.
  Overhead charged is what the plugin can attribute: the leading system
  message in the list it is given. The host's own system prompt and tool
  schemas are not charged (option A, approved by Kosta). Hermes passes its
  system prompt to `compress()` separately and never sends tool schemas to
  the engine, so under Hermes the check is in practice the newest turn alone
  against the budget. Hermes'
  `current_tokens` is often real provider usage plus an estimate of what was
  appended since, so `current_tokens` minus an estimate of the messages can be
  drift on compactable history, and two usage anchors over the same history
  leave the same drift: a repeated gap is not evidence of fixed overhead. The
  plugin API has no source that attributes the host's overhead before the
  compaction decision (`compress()` and `should_compress()` get only the
  figure; `select_context()` sees the request messages but not the tool
  schemas, and the host ignores its exceptions; `pre_api_request` runs after
  compaction for the request already being sent). The gap is reported as `observed_host_gap_tokens`
  (measured with Hermes' own `estimate_messages_tokens_rough` when available),
  `host_gap_tokens` stays 0 and `overhead_known` is false. The compaction
  threshold, overflow recovery and assembly budget still use the host's
  figure unchanged.
  During a boundary cooldown the engine hooks still request one no-summary
  `compress()` admission pass when the turn, or the host's figure, exceeds the
  budget; summary work stays held back. That state belongs to one request: a
  completed transcript ingested by `post_llm_call` does not stand in for the
  next request, and a refusal, a provider response (with or without usage) or
  the next turn's `pre_llm_call` ends it.
  Hermes' local clients show the error text; its chat gateway shows a generic
  failure reply.
  Limitations: host paths that never call the engine (for example
  `compression_enabled` off) are not covered. Hermes' in-loop pre-API check
  only runs with more than one message, so a one-message request whose
  message-only estimate misses the turn-start threshold gets neither check,
  even when the system prompt and tools push it over the budget. Outside a
  cooldown, a short transcript whose host estimate is below the compaction
  threshold, where Hermes skips the turn-start hooks, is not covered either:
  the in-loop `should_compress()` then gets only a below-threshold figure and
  no messages, and an admission pass for every such request was not added.
  This is not limited to small windows. When the host's estimate and the
  guard's count agree it only arises where `0.85 x window` exceeds the budget
  (windows under about 107K), but Hermes' rough estimate can undercount
  token-dense text by half or more, so a large window is bypassed too: at a
  500K window (threshold 425K, budget 484K) a three-message request whose
  newest turn is 510,004 tokens by cl100k is estimated at about 255K, gets
  no turn-start check, and reaches the provider (found in review with a mocked
  provider). The same text after enough history to reach the turn-start check
  is refused. The plugin cannot inspect text the host never hands it.
  Because the host's system prompt and tools are never charged, a turn that
  fits only without them is sent, and the provider's own overflow error stops
  it instead. Backlog compaction and the compaction threshold are unchanged.

## v1.0.0-rc.1 - 2026-09-03

### Highlights

- Harden untrusted prompt, externalized-payload, dependency, and SQLite file
  boundaries while keeping optional assertion, query-view, pre-answer evidence,
  embedding, and adaptive-retrieval paths disabled by default (#557).
- Preserve active-runtime slash-command routing and durable cumulative
  compaction telemetry across session rollover, restart, concurrent updates,
  and response-hook persistence (#526).
- Make concurrent startup safer by serializing deep FTS bootstrap repair and by
  reconciling legitimate transient SQLite rollback-journal disappearance
  without relaxing stable symlink, hardlink, or path-swap rejection (#570,
  `c368323`).

### Changed

- #526 binds slash commands to the active runtime and makes cumulative
  compaction counts durable across restart and session rollover.
- #557 adds exact 900,000-token caps for the three proven bare Codex routes on
  `openai-codex`, publishes the host-owned dependency assurance contract, and
  hardens prompt, payload, storage, backup, and sidecar boundaries.
- #570 serializes constructor-time FTS repair, rechecks the complete FTS state
  after acquiring ownership, and preserves caller-owned transaction behavior.
- `c368323` tolerates only verified transient rollback-journal disappearance or
  unlink windows during SQLite artifact restriction. It also replaces a
  scheduler-sensitive Voyage timing assertion with deterministic bounded-return
  and exactly-once-dispatch synchronization; production provider behavior is
  unchanged.

### Upgrade and rollback notes

- This is a prerelease candidate, not the stable v1.0.0 release. The tag-driven
  workflow marks it as a prerelease and does not make it the latest release.
- Before updating, use `/lcm backup` while Hermes is live, or stop every SQLite
  writer and copy `lcm.db`, `lcm.db-wal`, and `lcm.db-shm` together as one
  quiescent snapshot. Update the plugin, restart Hermes, send one normal
  message, then verify `plugin_version: 1.0.0-rc.1` and the expected database
  path with `lcm_status`.
- The core schema remains version 5. No manual migration or embedding backfill
  is required, and a stock/default-off upgrade creates no optional feature
  tables. Restore the pre-upgrade snapshot before downgrading if an optional
  store was enabled after the update.

## v0.21.0-rc2 - 2026-08-05

### Changed

- #492 corrects the optional `tiktoken` trajectory-state chunking path to
  preserve UTF-8 character boundaries while keeping each decoded chunk within
  its token budget. If the budget cannot contain one complete Unicode
  character, the path fails explicitly instead of emitting replacement
  characters.

## v0.21.0-rc1 - 2026-08-03

### Highlights

- Add the trajectory/experience-memory subsystem and the opt-in assertion,
  evidence, query-view, and adaptive-retrieval surfaces delivered by the
  consolidated wave-1 merge (#436).
- Keep the core SQLite schema at version 5. New feature stores use additive,
  named migrations in the same profile database, while disabled/default-off
  installs do not create optional assertion, query-view, or embedding tables.
- Improve large-store and startup behavior with bounded vector/metadata work,
  lock-contention retry during WAL conversion, and deferred temporal-rollup
  maintenance (#361, #440, #446, #447).

### Changed

- #436 adds the consolidated trajectory/experience-memory, retrieval,
  exact-evidence, citable-delivery, privacy, scale, and release-validation wave.
  Its committed benchmark results are directional evidence for the documented
  harness and corpus, not universal provider or workload guarantees.
- #361 retries WAL conversion when connection setup meets lock contention.
- #440 moves temporal-rollup maintenance off the session-start critical path;
  bounded background work is eventual and `lcm_recent` retains its fallback.
- #446 and #447 batch large fixture setup for embedding/vector metadata release
  coverage without changing runtime behavior.

### Upgrade notes

- Back up `lcm.db`, update the plugin checkout, restart Hermes, send one normal
  message, then verify `plugin_version: 0.21.0-rc1` and the expected database
  path with `lcm_status`. The core schema remains version 5.
- No manual core migration or embedding backfill is required from v0.20.0.
- Query/evidence tool schemas are exposed after upgrade, but assertion
  extraction, assertion storage, query-view storage, pre-answer evidence, and
  adaptive retrieval remain opt-in. Review provider/privacy boundaries before
  enabling model- or embedding-backed paths.

## v0.20.0 - 2026-07-23

Release focus: Lossless-Claw parity plus the merged cross-session recall and temporal retrieval stack.

- Completed the five selected Lossless-Claw parity behaviors: recoverable active-replay stubs for large externalized tool results; token-bounded fresh tails that preserve the newest message and complete tool-call/result groups; dry-run-first historical tool-output backfill with guarded rollback; bounded active-session externalized-payload search with strict ownership and recoverability checks; and bounded atomic threshold full sweeps with one final active-context publication. (#380, #381, #382, #413)
- Shipped the merged #413 recall and temporal surface: `lcm_recall`, `lcm_recent`, and `lcm_load_session`; semantic and hybrid retrieval over summaries and message chunks; temporal rollups with bounded fallback; optional proactive recall; and the corresponding benchmark and reproduction documentation.
- Release boundary: stock installs keep large-output externalization, active-replay stubbing, embeddings, temporal rollups, proactive recall, and threshold full sweeps disabled by default. Payload search requires explicit `content_scope`; historical backfill remains an operator-invoked, dry-run-first command. Committed benchmark results are directional evidence under their documented model and harness, not a universal provider-parity claim. This release does not include the later work tracked in #423, #434, or #436.

## v0.19.0 - 2026-07-07

Release focus: data-safety hardening, operator diagnostics, import tooling, benchmarking, and the WS5 engine decomposition.

- Hardened lossless storage and replay boundaries: GC tombstones preserve surrounding text, ingest failures surface in status/doctor, ignored-message drops are counted, persisted Hermes tool outputs and redacted durable retries replay losslessly, and auxiliary bypass/session fallback edge cases are covered. (#298, #308, #310, #312, #313)
- Strengthened storage and downgrade safety with serialized lifecycle/DAG writes, monotonic frontiers, path-contained externalized payloads, ReDoS-safe redaction, wrapped-base64 handling, a summary spend guard, and a schema-too-new open guard. (#300, #301, #302)
- Added operator and migration surfaces: read-only `lcm_inspect`, JSONL session export import, compression no-op status, compaction telemetry, benchmark-backed preset validation, and steady-state hot-path benchmarks. (#295, #303, #306, #307, #309, #320)
- Added CI-backed ruff linting and release/validation-friendly tooling updates, including follow-up JSONL import hardening and metadata JSON access through `MessageStore`. (#314, #315, #316)
- Began and documented the behaviour-preserving WS5 decomposition of the ~9k-line `engine.py`: stateful method clusters became `*Mixin` classes (`compaction.py`, `reconcile.py`, `aux_session.py`, `placeholder_ledger.py`) mixed back into `LCMEngine`, and pure/helper groups became plain modules (`engine_registry.py`, `codex_routing.py`, `sqlite_util.py`, `runtime_identity.py`, `message_analysis.py`). (#323, #324, #325, #326, #327, #328, #329, #330, #331, #332, #333, #334, #335, #336, #337, #338, #339)

## v0.18.1 - 2026-06-30

Release focus: compaction privacy, clone/hook integrity, doctor signal accuracy, and model-context safety.

- Excluded ignored backlog and stripped injected context before compaction, preventing ignored or synthetic context from entering LCM summaries. (#283, #282)
- Preserved Discord lane metadata, active LCM clone resolution, and context metadata through cloned engines and post hooks. (#292, #293, #289)
- Hardened runtime identity, raw tool call integrity refs, payload integrity checks, and doctor path/lifecycle diagnostics. (#281, #278, #279, #291, #273, #280)
- Updated Codex OAuth effective context window safety defaults. (#274, #276)
- Completed focus-topic demotion behavior and preserved raw session ownership across compression rollover. (#268, #269)
- Refreshed operator docs, community-health files, and release-validation guidance. (#272)

## v0.18.0 - 2026-06-18

Release focus: retrieval depth, durability, status provenance, and long-session correctness.

- Added recursive evidence support for `lcm_expand_query`, improving synthesized answers from expanded LCM context. (#266)
- Hardened externalized payload durability. (#265)
- Avoided duplicate ingest protection work on hot paths. (#262)
- Aggregated DAG status stats for cheaper health surfaces. (#264)
- Preserved source lineage after long sessions. (#263)
- Surfaced LCM config provenance in runtime status. (#261)
- Fixed per-turn ingest for WebUI sessions and batch timestamp deduplication. (#260)

## v0.17.0 - 2026-06-14

Release focus: automatic focus-topic derivation and lifecycle hygiene.

- Added auto-derived focus topics during compression.
- Added empty lifecycle-row garbage collection to prevent unbounded accumulation. (#256)
- Improved runtime context indicators.

## v0.16.x - 2026-06

Release focus: engine isolation, WAL durability, database-path clarity, and startup cost control.

- Isolated LCM engine state per agent. (#247)
- Preferred bound sessions on sibling chains when the host has zero DAG.
- Tuned compaction defaults and clarified context-threshold ownership. (#245)
- Clarified `LCM_DATABASE_PATH` override behavior. (#249)
- Hardened WAL durability and graceful-close checkpoints. (#237)
- Throttled startup FTS integrity checks to reduce launch time. (#236)

## Links

- GitHub Releases: https://github.com/stephenschoettler/hermes-lcm/releases
- Release workflow: [`.github/workflows/release.yml`](.github/workflows/release.yml)
- Validation expectations: [`CONTRIBUTING.md`](CONTRIBUTING.md)
