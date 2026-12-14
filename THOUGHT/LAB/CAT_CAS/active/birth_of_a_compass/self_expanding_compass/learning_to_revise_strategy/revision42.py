"""Propose a signed delay from costly surprises and run a randomized comparison.

FRAME: bridge
CONSTRUCTION INPUTS: only the selected arm's fees, stopping trits and private random bits
VERIFICATION INPUTS: separate evaluator, mirrored decisions, no-write and instant-edit controls
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices

DeepSeek V4.1 Flash via OpenCode Go supplied the update and diagnosis.
The coordinator supplied the Lag import, expanded metering, layout and audit fields.
"""
import random
from collections import Counter, deque
from lag40 import Lag


def sparse(history, patch, arm, work=None):
    d, p = patch
    if d > 0 and len(history) >= d:
        v = p * history[-d]
        if v:
            return 16 if v < 0 else 17
    for v in reversed(history):
        if work is not None:
            work['fallback'] += 1
        if v:
            return 16 if v < 0 else 17
    return arm


class Revision:
    WARMUP, MISS_FEE, MIN_PAIRS = 16, 85, 8
    COHERENCE, MARGIN = 0.75, 20
    MAX_DISAGREE, MAX_JOBS = 8, 80

    def __init__(self, params, seed, mode="learn", fixed=1):
        self.mode, self.fixed = mode, fixed
        self.lag = Lag(params)
        self.rng = random.Random(seed)
        self.arm, self.pending, self.patch = 17, None, None
        self.work, self.events = Counter(), []
        self.hist = deque(maxlen=128)
        self.misses, self.t = [], 0
        self.proposed, self.trial_start = None, 0
        self.trial_n = self.trial_score = self.trial_inc = self.trial_chal = 0

    def advance(self, x, fee):
        work = self.work
        self.t += 1
        t = self.t
        work['update'] += 1
        self.hist.append(x)
        if self.proposed is None and x and fee > self.MISS_FEE and (x > 0) != (self.arm == 17):
            self.misses.append(t)
        work['expiry'] += len(self.misses)
        self.misses = [u for u in self.misses if t - u < 128]
        if self.pending is not None:
            inc, chal, chosen = self.pending
            self.pending = None
            work['score'] += 1
            self.trial_n += 1
            if chosen == inc:
                self.trial_score += 2 * (fee - self.MISS_FEE)
                self.trial_inc += 1
            else:
                self.trial_score -= 2 * (fee - self.MISS_FEE)
                self.trial_chal += 1
        if self.proposed is not None and (self.trial_n >= self.MAX_DISAGREE or t - self.trial_start >= self.MAX_JOBS):
            p = self.proposed
            n, sc = self.trial_n, self.trial_score
            ok = (sc > self.MARGIN and n >= 6 and self.trial_inc > 0 and self.trial_chal > 0)
            kind = "veto" if ok and self.mode == "veto" else "install" if ok else "reject"
            if ok and self.mode != "veto":
                self.patch = p
                work['install'] += 1
            self.events.append(dict(kind=kind, t=t, patch=p, n=n, score=sc, new=self.trial_chal))
            self.proposed = None
        if self.proposed is None and len(self.misses) >= 3 and t >= self.WARMUP:
            errs = len(self.misses)
            found = self._diagnose()
            self.misses.clear()
            if found is not None:
                p, strength = found
                self.events.append(dict(kind="propose", t=t, patch=p, errors=errs, strength=strength))
                if self.mode == "blind":
                    self.patch = p
                    work['install'] += 1
                    self.events.append(dict(kind="install", t=t, patch=p, n=0, score=0))
                else:
                    self.proposed = p
                    self.trial_start, self.trial_n, self.trial_score = t, 0, 0
                    self.trial_inc = self.trial_chal = 0
                    self.pending = None
        if self.patch is not None:
            work['sparse'] += 1
            inc = sparse(self.hist, self.patch, self.arm, work)
        else:
            work['lag'] += 10
            sign, _ = self.lag.advance(x)
            inc = self.arm if sign == 0 else (17 if sign > 0 else 16)
        if self.proposed is not None:
            work['comparison'] += 1
            work['sparse'] += 1
            chal = sparse(self.hist, self.proposed, self.arm, work)
            if chal != inc:
                work['rng'] += 1
                chosen = inc if self.rng.getrandbits(1) == 0 else chal
                self.pending, self.arm = (inc, chal, chosen), chosen
            else:
                self.pending = None
                self.arm = inc
        else:
            self.pending = None
            self.arm = inc
        return self.arm

    def _diagnose(self):
        work = self.work
        work['diag'] += 1
        hist = list(self.hist)
        work['copy'] += len(hist)
        n = len(hist)
        changes, last = [], 0
        for i, v in enumerate(hist):
            work['scan'] += 1
            if v and v != last:
                changes.append(i)
                last = v
        gaps = [changes[i] - changes[i - 1] for i in range(1, len(changes))]
        work['gaps'] += len(gaps)
        if self.mode == "fixed":
            cands = [self.fixed]
        else:
            if not gaps:
                return None
            # Comparison budget for both sorts, building the set and filtering.
            work['order'] += 2 * len(gaps) * (1 + len(gaps).bit_length())
            sg = sorted(gaps)
            med = sg[len(sg) // 2]
            uniq = sorted(set(gaps), key=lambda g: (abs(g - med), g))
            cands = [med] + [g for g in uniq if g != med][:2]
        best = None
        for d in cands:
            work['candidate'] += 1
            if d <= 0:
                continue
            pos = neg = 0
            for i in range(d, n):
                work['scan'] += 1
                a, b = hist[i - d], hist[i]
                if a and b:
                    if a * b > 0:
                        pos += 1
                    else:
                        neg += 1
            total = pos + neg
            if total < self.MIN_PAIRS:
                continue
            polarity = 1 if pos >= neg else -1
            strength = max(pos, neg) / total
            patch = (d, polarity)
            if patch == self.patch or strength < self.COHERENCE:
                continue
            if best is None or (strength, total) > (best[1], best[2]):
                best = (patch, strength, total)
        return None if best is None else (best[0], best[1])
