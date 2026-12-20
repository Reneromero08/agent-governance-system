"""Derive possible successor laws from a relation and newly executable moves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_revision.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a predictive relation after acquiring new actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic register model, no hardware or learning-speed claim
"""
from itertools import permutations
from transfer_wall import infer

POINTS = bytes(range(8))
QUESTIONS = tuple(map(bytes,permutations(POINTS,3)))


def after(p,h):
    return bytes(p[i] for i in h)


def exchange(row):
    return (1<<row[6])|(1<<row[7])


class Laws:
    def __init__(self,f,moves):
        # A canonical representative fixes 0,1,2. The old completion rule
        # supplies the unique right factor enforcing that normalization.
        old = {t:bytes(infer(f,dict(enumerate(t)))) for t in QUESTIONS}
        def normal(p):
            return after(p,old[bytes(p.index(i) for i in range(3))])
        self.frames = [POINTS]
        seen = set(self.frames)
        self.transitions = []
        for p in self.frames:
            edges = []
            for move in moves:
                nxt = normal(after(move,p))
                if nxt not in seen:
                    seen.add(nxt)
                    self.frames.append(nxt)
                edges.append(self.frames.index(nxt))
            self.transitions.append(edges)
        self.full = (1<<len(self.frames))-1
        self.tables = []
        self.responses = {t:{} for t in QUESTIONS}
        for i,p in enumerate(self.frames):
            tr = bytes.maketrans(POINTS,p)
            law = {t.translate(tr):h.translate(tr) for t,h in old.items()}
            self.tables.append(law)
            for t,h in law.items():
                masks = self.responses[t]
                key = exchange(h)
                masks[key] = masks.get(key,0)|(1<<i)


class Compass:
    def __init__(self,laws):
        self.laws = laws
        self.live = 1

    def committed(self):
        return self.live.bit_length()-1 if self.live.bit_count()==1 else None

    def ask(self,t):
        if (i:=self.committed()) is not None:
            return exchange(self.laws.tables[i][t])
        n = self.live.bit_count()
        return min((abs(n-2*(mask & self.live).bit_count()),key)
                   for key,mask in self.laws.responses[t].items() if mask & self.live)[1]

    def observe(self,t,query,ok):
        compatible = self.laws.responses[t][query]
        if not ok:
            compatible ^= self.laws.full
        if not compatible:
            raise ValueError('consequence outside every generated law')
        keep = self.live & compatible
        self.live = keep or compatible
        return not keep
