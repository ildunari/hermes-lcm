"""Public exception types raised by hermes-lcm to its host.

Hosts can match ``error.code`` without importing the plugin; this module is the
stable import path for those that do.
"""

from .oversized_turn import OVERSIZED_TURN_ERROR_CODE, OversizedTurnError

__all__ = ["OVERSIZED_TURN_ERROR_CODE", "OversizedTurnError"]
