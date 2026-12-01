"""Shared classification labels for contradiction and verification stages."""

from enum import Enum


class Classification(str, Enum):
    """Allowed claim-pair classification labels."""

    CONTRADICTION = "CONTRADICTION"
    CONSISTENT = "CONSISTENT"
    RELATED_BUT_NOT_CONTRADICTORY = "RELATED_BUT_NOT_CONTRADICTORY"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
