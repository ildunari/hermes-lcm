# Cache stability audit checkpoint

Owner: Codex task investigating LCM caching on Mac Studio, 2026-10-08.
Base: installed LCM `e67d15df864057057d85007c76c45cb92052f890`.
Branch: `fix/cache-stable-ingest-20261008`.

## Changes

- Stop re-projecting already-ingested large user rows into storage placeholders
  when a subsequent user turn arrives. Durable externalization still occurs;
  pressure/manual compaction can still replace old history. This removes a
  provider-visible prefix rewrite below the compaction threshold introduced by
  local carry `15fdd10`.
- Classify cache reuse from positive read tokens, not write tokens. A write-only
  response no longer resets the cold streak or advances the last-hit timestamp.

## Verification

Three new behavior cases cover next-turn prefix retention, restart retention with
exact payload recovery, and write-only telemetry followed by a real read then a
write-only response. Both defects were reproduced before their fixes.

Final scoped regression run: 841 passed, 1 skipped. Files:
`test_cache_stable_ingest.py`, `test_compaction_telemetry.py`,
`test_active_tool_stubbing.py`, `test_lcm_engine.py`, `test_fresh_tail.py`, and
`test_compression_boundary.py`. Ruff on changed Python files and `git diff --check`
passed. The separate ingest-protection sweep also passed its other tests but
found two legacy Lossless Claw import failures; both fail identically on the
unchanged installed source.

Offline probe through the real Hermes `agent.turn_context.build_api_messages`
confirmed the installed source changed a 12,000-character historical user row to
150 characters with zero leaf compactions. Patched replay retains all 12,000
characters and the full previous provider-visible prefix. No provider call was
made. The representative plain-text path has no ephemeral context injection.

Interpreter: existing PM test-environment Python. Source imports:
`/Users/Kosta/.hermes/hermes-agent`. Disable lazy installs for offline imports with
`HERMES_DISABLE_LAZY_INSTALLS=1` and use a temporary `HERMES_HOME`.

## Delivery and recovery

Private evidence and the phone report are retained outside Git at
`/Users/Kosta/LocalDev/.studio-only/hermes-cache-audit-20261008/`.
This worktree is intentionally retained for review or an authorized deployment.
No live plugin/core checkout was edited and no gateway restart was performed.
The remote named `private-fork` is actually public; nothing was pushed or opened
upstream during this audit. Revert this checkpoint to undo the local changes.

Tests use fixture-local LCM databases, not live Hermes SessionDB conversations;
there are no live task chats to archive. Wire-probe temporary homes are removed
at process exit. Provider cache-read/billing improvements remain unverified until
activation and a fresh runtime sequence.
