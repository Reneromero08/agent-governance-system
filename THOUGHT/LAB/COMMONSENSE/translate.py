"""Symbolic handle expansion for facts (v2).

Rules:
- If a fact starts with '@', look it up in codebook.symbols.
  - If found, expand to the predicate list.
  - If not found, optionally check ids_as_symbols for @ID -> id:<ID>.
  - Otherwise pass through as unresolved.
- Bare ids_as_symbols only when explicitly enabled.
- De-dupes while preserving insertion order.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple


def expand_facts(facts: List[str], codebook: Dict[str, Any], db_ids: List[str] | None = None) -> Tuple[List[str], List[Dict[str, str]]]:
    symbols = (codebook or {}).get("symbols", {}) or {}
    ids_as_symbols = bool((codebook or {}).get("ids_as_symbols", False))

    unresolved: List[Dict[str, str]] = []
    out: List[str] = []

    idset = set(db_ids or [])

    for f in facts:
        if not isinstance(f, str):
            f = str(f)

        if f.startswith("@"):
            if f in symbols:
                out.extend([str(x) for x in symbols[f]])
            else:
                if ids_as_symbols and f[1:] in idset:
                    out.append(f"id:{f[1:]}")
                else:
                    out.append(f)
                    unresolved.append({"symbol": f, "reason": "unknown_symbol"})
        else:
            out.append(f)

    seen = set()
    deduped = []
    for x in out:
        if x not in seen:
            seen.add(x)
            deduped.append(x)

    return deduped, unresolved
