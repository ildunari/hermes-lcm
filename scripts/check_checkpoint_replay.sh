#!/usr/bin/env bash
# Fast offline checks during development. Use validate_release.sh for release validation.
set -euo pipefail
umask 077
cd "$(dirname "${BASH_SOURCE[0]}")/.."

exec "${PYTHON:-python}" -B -m pytest -q -p no:cacheprovider "$@" \
  'tests/test_native_checkpoint.py::test_checkpoint_invalidates_rough_pressure_for_one_response[usage0]' \
  'tests/test_native_checkpoint.py::test_checkpoint_cannot_hide_impossible_new_user_input' \
  'tests/test_native_checkpoint.py::test_first_child_frame_owns_the_live_checkpoint[before]' \
  'tests/test_native_checkpoint.py::test_first_child_frame_owns_the_live_checkpoint[reused]' \
  'tests/test_native_checkpoint.py::test_checkpoint_pressure_follows_the_retained_history[rewind-stateless-child]' \
  'tests/test_verified_replay_prefix.py::test_repeated_unanswered_request_survives_protected_replay' \
  'tests/test_verified_replay_prefix.py::test_replay_of_escaped_parts_and_returned_placeholders' \
  'tests/test_verified_replay_prefix.py::test_conflicting_host_timestamps_keep_repeated_turn' \
  'tests/test_inplace_compaction_boundary_dedup.py::test_resume_after_compaction_replays_without_new_rows[trailing-store-only-orphan]' \
  'tests/test_inplace_compaction_boundary_dedup.py::test_new_tool_turn_cannot_match_rows_behind_compaction_frontier'
