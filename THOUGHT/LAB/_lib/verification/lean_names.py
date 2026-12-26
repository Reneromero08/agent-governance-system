"""Lean navigation for stripped source. Name discovery cannot certify a proof."""
import re


_DECL_THEOREM_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+)?(?:theorem|lemma)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)
_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_'.]*)")
_SECTION_RE = re.compile(r"^\s*section(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\b")
_END_RE = re.compile(r"^\s*end(?:\s+([A-Za-z_][A-Za-z0-9_'.]*))?\s*$")


def declarations(stripped: str):
    """Yield (qualified name, line) for the HOLO and FormalGen ASCII declaration subset."""
    scopes = []
    for number, line in enumerate(stripped.splitlines(), 1):
        m_ns = _NAMESPACE_RE.match(line)
        if m_ns:
            scopes.append(("namespace", m_ns.group(1).split(".")))
            continue
        m_sec = _SECTION_RE.match(line)
        if m_sec:
            name = m_sec.group(1)
            scopes.append(("section", name.split(".") if name else []))
            continue
        m_end = _END_RE.match(line)
        if m_end:
            target = m_end.group(1).split(".") if m_end.group(1) else None
            if target is None:
                if scopes:
                    scopes.pop()
            else:
                rem = list(target)
                while rem and scopes:
                    kind, parts = scopes[-1]
                    if not parts:
                        scopes.pop()
                        continue
                    if len(rem) >= len(parts) and rem[-len(parts):] == parts:
                        rem = rem[:-len(parts)]
                        scopes.pop()
                    elif parts[-len(rem):] == rem:
                        scopes[-1] = (kind, parts[:-len(rem)])
                        rem = []
                    else:
                        break
            continue
        m_thm = _DECL_THEOREM_RE.match(line)
        if m_thm:
            prefix = [p for kind, parts in scopes if kind == "namespace" for p in parts]
            yield ".".join(prefix + [m_thm.group(1)]), number


def declared_theorems(stripped: str) -> list[str]:
    """Keep source order and duplicates for callers that check the full inventory."""
    return [name for name, _ in declarations(stripped)]
