"""Full Lean reports for a reviewed source, including all continuation lines."""
from _lib.verification.proof import receipt

SOURCE = "Identity.lean"
DIGEST = "d5a6db790c84ef23335945ce45cfe90e3f5bb8b0015387d789a20b8dac89483f"


def prove(root):
    return receipt(root, SOURCE, DIGEST, expected=1)
