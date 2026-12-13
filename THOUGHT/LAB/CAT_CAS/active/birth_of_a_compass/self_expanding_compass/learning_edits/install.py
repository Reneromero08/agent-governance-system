"""Draw only public installation catalogues and common opportunities for proposed edits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
from dataclasses import dataclass
import numpy as np

from anchor import check, digest

WIDTHS = (140, 200, 650)


@dataclass
class Installation:
    law: np.ndarray
    moves: np.ndarray
    ties: np.ndarray
    start: np.ndarray
    seed: int
    attempts: int

    def fingerprint(self):
        return digest(self.law.astype("<i4").tobytes()+self.moves.astype("<i4").tobytes()+
                      self.ties.astype("i1").tobytes()+self.start.astype("i1").tobytes())


def catalogue(rd, n, rng):
    block = rng.integers(0, 2, (n, 8, 8), dtype=np.int32)*2-1
    if rd == 2:
        block *= rng.random(block.shape) < .48
    elif rd == 3:
        block *= rng.choice([0, 1, 3, 4], p=[.82, .02, .10, .06], size=block.shape).astype(np.int32)
    rows = np.concatenate([block, -block], axis=1)
    mats = np.concatenate([rows, -rows], axis=2)
    idx = np.arange(n)[:, None, None]
    u = rng.permuted(np.broadcast_to(np.arange(16), (n, 16)), axis=1)
    v = rng.permuted(np.broadcast_to(np.arange(16), (n, 16)), axis=1)
    law = mats[idx, u[:, :, None], v[:, None, :]].reshape(n, 256)
    keys = {min(a.tobytes(), (-a).tobytes()) for a in law}
    if len(keys) != n or not law.any(axis=1).all():
        return None
    check(np.max(np.abs(law)) <= 4 and not np.any(law.reshape(-1, 16, 16).sum(axis=2))
          and not np.any(law.reshape(-1, 16, 16).sum(axis=1)), "Unbalanced law")
    return law


def installation(rd, offset, index, start):
    seed = 83100000+100000*rd+offset+index
    rng = np.random.default_rng(seed)
    easy = offset == 30000
    attempts = 0
    # Smaller quiet controls test the no-edit branch at every round.
    while True:
        law = catalogue(rd, 16 if easy else WIDTHS[rd-1], rng)
        attempts += 1
        if law is None:
            continue
        q = (start @ law.T).T.tolist()
        unique = {tuple(x) for x in q} | {tuple(-v for v in x) for x in q} | {(0, 0, 0)}
        if (len(unique) == 2*len(law)+1) == easy:
            break
    moves = np.stack([rng.choice(768, 16, replace=False) for _ in range(16)])
    ties = rng.integers(0, 3, size=16) == 0
    return Installation(law, moves, ties, start, seed, attempts)


def stream(rd, offset, n, start):
    return [installation(rd, offset, i, start) for i in range(n)]
