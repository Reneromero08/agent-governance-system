"""Pure Compass guest record helpers. No guest, executable or external command runs here."""
from hashlib import sha256
import re
import struct


def chained_tape(seed_bytes, n_words=1024):
    """Wall 3 SHA chain, distinct from the Waves 26D-35 integer LCG."""
    if type(seed_bytes) is not bytes or type(n_words) is not int or n_words < 0:
        raise ValueError("Expected a byte seed and a nonnegative word count")
    words = []
    block = seed_bytes
    for _ in range((n_words + 7) // 8):
        block = sha256(block).digest()
        words.extend(struct.unpack("<8I", block))
    return words[:n_words]


def tape_digest(words):
    """Hash LE32 words with the historical modulo-2^32 encoding."""
    h = sha256()
    for word in words:
        if type(word) is not int:
            raise ValueError("Expected integer words")
        h.update(struct.pack("<I", word & 0xFFFFFFFF))
    return h.hexdigest()


def telemetry(line, *, label, fields=None):
    """Parse one tagged record. Give the entire field set for a frozen schema."""
    if not isinstance(line, str) or len(line.splitlines()) != 1:
        raise ValueError("Expected one telemetry line")
    tokens = line.split()
    if len(tokens) < 2 or tokens[0] != label:
        raise ValueError("Unexpected or empty telemetry record")
    result = {}
    for token in tokens[1:]:
        key, sep, value = token.partition("=")
        if (not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
                or key in result or not re.fullmatch(r"[+-]?[0-9]+", value)):
            raise ValueError("Malformed or repeated telemetry field")
        result[key] = int(value)
    if fields is not None and (isinstance(fields, str) or result.keys() != set(fields)):
        raise ValueError("Telemetry schema mismatch")
    return result


_BASE = r"v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt"
_MNEMONIC = re.compile(_BASE)
_LINE = re.compile(r"\t(?:" + _BASE + r"|lzcnt)\b")
_SYMBOLS = r"shm_open|shm_unlink|memfd_create"


def audit_listing(disassembly, undefined, *, profile):
    """Count exactly as the selected historical objdump -d and nm -u reader.

    This reports counts only. A zero count does not prove that a binary or
    tool output is authentic. Verify tool exit status and input pins separately.
    """
    if profile not in ("53c", "54b-55b", "56a-58c"):
        raise ValueError("Choose a reviewed Compass audit profile")
    if not isinstance(disassembly, str) or not isinstance(undefined, str):
        raise ValueError("Expected both tool outputs")
    lines = profile == "56a-58c"
    total = banned = 0
    for row in disassembly.splitlines():
        if lines:
            if not re.match(r"^\s*[0-9a-f]+:\t", row):
                continue
            hit = _LINE.search(row)
        else:
            parts = row.split("\t")
            if len(parts) < 3 or not parts[2].strip():
                continue
            hit = _MNEMONIC.fullmatch(parts[2].split()[0])
        total += 1
        banned += int(hit is not None)
    if not total:
        raise ValueError("No recognized instructions")
    symbols = _SYMBOLS + (r"|shmget|shmat" if lines else "")
    matches = sorted(set(re.findall(r"\b(?:" + symbols + r")\b", undefined)))
    result = dict(total_insns=total, banned_avx_bmi_count=banned, shm_syms=matches)
    if profile == "53c":
        result["exists"] = True
    return result
