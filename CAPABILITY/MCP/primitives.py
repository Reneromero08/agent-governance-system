#!/usr/bin/env python3
"""
MCP Primitives - Shared bounds and helper utilities for CAPABILITY/MCP.
"""

from __future__ import annotations

from typing import Any

# Hard upper bound on results returned by list/search MCP tools.
MAX_RESULTS_PER_PAGE = 500


def clamp_limit(
    value: Any,
    default: int = 20,
    minimum: int = 1,
    maximum: int = MAX_RESULTS_PER_PAGE,
) -> int:
    """Coerce an untrusted limit argument into [minimum, maximum]."""
    try:
        n = int(value) if value is not None else default
    except (TypeError, ValueError):
        return default
    return max(minimum, min(n, maximum))
