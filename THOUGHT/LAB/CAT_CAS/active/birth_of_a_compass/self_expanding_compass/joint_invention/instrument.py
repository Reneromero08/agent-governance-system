"""Use one sign table per purchase, keep all compatible rules and certify both hits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from functools import lru_cache

from base_joint import BOOK, check, ident
from hunter import columns
from wave_readout import atlas, encode


@lru_cache(None)
def parity(mask):
    # Compile the previous single-mode instrument in the same address space.
    return sum(1 << i for i in range(256) if (i & mask).bit_count() % 2)


class Reader:
    def __init__(self, code, bits):
        self.code = code
        self.probes = encode(bits)
        self.lookup, self.flat = atlas(bits)

    def calibrate(self, family, cues, buy):
        check(type(family) is int and family in (0, 1) and len(cues) == 2 and
              all(type(v) is int and 0 <= v < 64 for v in cues) and
              (cues[0] ^ cues[1]).bit_count() == 1, "Invalid calibration")
        book = BOOK[family]
        left, observations = list(range(384)), []
        for i, cue in enumerate(cues):
            signature = tuple(buy(i, v) for v in self.probes)
            if signature not in self.lookup:
                return dict(rule=None, surviving=left, observations=observations,
                            status="flat" if signature == self.flat else "unknown")
            mask, sign = self.lookup[signature]
            if mask not in book:
                return dict(rule=None, surviving=left, observations=observations, status="unknown")
            confirmed = buy(i, parity(mask))
            if confirmed != 128*(-1)**sign:
                return dict(rule=None, surviving=left, observations=observations, status="unknown")
            cols = columns(self.code, cue)
            left = [h for h in left if book[cols[h]] == mask]
            observations.append(dict(cue=cue, joint=list(signature), mask=mask, calibration=confirmed,
                                     survivor_count=len(left), commitment=ident(left)))
        return dict(rule=left[0] if len(left) == 1 else None, surviving=left, observations=observations,
                    status="ready" if len(left) == 1 else "unknown")

    def follow(self, record, cues, buy):
        rule = record["rule"]
        check(record["status"] == "ready" and type(rule) is int and 0 <= rule < 384 and
              record["surviving"] == [rule] and len(record["observations"]) == 2, "Not certified")
        check(len(cues) == 2 and all(type(v) is int and v in range(64) for v in cues) and
              len(set(cues+[k["cue"] for k in record["observations"]])) == 4, "Old cue reused")
        results = []
        for slot, cue in enumerate(cues, 2):
            mask = BOOK[record["family"]][columns(self.code, cue)[rule]]
            reply = buy(slot, parity(mask))
            results.append(dict(cue=cue, mask=mask, sign=int(reply < 0) if abs(reply) == 128 else None))
        return results
