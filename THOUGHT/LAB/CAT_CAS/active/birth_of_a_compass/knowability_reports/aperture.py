"""Synthesize experiments using one transported coordinate at a time.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on synthetic sliding boards
CARRIER: catalytic_tape
REPRO: python3 -B audit_aperture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing active observation with reversible moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from collections import Counter


def supported(rows):
    """Exact union of all perfect matchings of a square bipartite graph."""
    owner = {}

    def augment(i, seen):
        for t in sorted(rows[i]):
            if t in seen:
                continue
            seen.add(t)
            if t not in owner or augment(owner[t], seen):
                owner[t] = i
                return True
        return False

    for i in rows:
        if not augment(i, set()):
            raise ValueError("inconsistent observations")
    reach = {i: {owner[t] for t in ts} for i, ts in rows.items()}
    for k in rows:
        for i in rows:
            if k in reach[i]:
                reach[i].update(reach[k])
    return {i: {t for t in ts if i in reach[owner[t]]} for i, ts in rows.items()}


class Reader:
    def __init__(self, graph, meter, arm):
        self.arm = arm
        self.moves = [dict(row) for row in graph.edges]
        self.back = {(c,b): a for b,row in enumerate(graph.edges) for a,c in row}
        self.delta = {(b,c): tuple(meter[b][t]-meter[c][t] for t in graph.goal)
                      for b,row in enumerate(graph.edges) for _,c in row}
        self.cache = {}
        self.work = Counter()

    def routes(self, b, x):
        # Record only the shortest word for each oriented crossing of x.
        if (b,x) not in self.cache:
            queue = [(b,x,b'')]
            seen = {(b,x)}
            tests = {}
            for v,y,w in queue:
                self.work['expanded'] += 1
                for a,c in self.moves[v].items():
                    if c == y:
                        tests[v,c] = w + bytes([a])
                    z = c, v if c == y else y
                    if z not in seen:
                        seen.add(z)
                        queue.append((*z,w+bytes([a])))
            self.cache[b,x] = [(word,self.delta[e]) for e,word in tests.items()]
            self.work['route_bytes'] += sum(map(len,tests.values()))
        return self.cache[b,x]

    def choose(self, b, origin, groups):
        best = None
        for x,i in enumerate(origin):
            if x == b or not any(len(s)>1 for s in groups[i]):
                continue
            for word,d in self.routes(b,x):
                if best is not None and len(word)>len(best):
                    continue
                self.work['tests'] += 1
                if any(len({d[t] for t in s})>1 for s in groups[i]):
                    if best is None or (len(word),word)<(len(best),best):
                        best = word
        return best

    def read(self, b, prior, pulse, audit):
        rows = supported(prior)
        parts = {i:[s] for i,s in rows.items()}
        origin = list(range(len(self.moves)))
        inverse = []
        trace = []
        while True:
            groups = parts if self.arm=='fixed' else {i:[s] for i,s in rows.items()}
            word = self.choose(b,origin,groups)
            audit(b,origin,rows,word)
            if word is None:
                break
            if len(inverse)+len(word)>10000:
                raise ValueError("budget")
            observations = []
            for a in word:
                c = self.moves[b][a]
                i = origin[c]
                d = self.delta[b,c]
                value = pulse(a)
                observations.append(value)
                inverse.append((self.back[b,c],value))
                if self.arm=='fixed':
                    split = []
                    for s in parts[i]:
                        blocks = {}
                        for t in s:
                            blocks.setdefault(d[t],set()).add(t)
                        split.extend(blocks.values())
                    parts[i] = split
                rows[i] = {t for t in rows[i] if d[t]==value}
                origin[b],origin[c] = origin[c],origin[b]
                b = c
            if self.arm=='live':
                rows = supported(rows)
                self.work['match'] += 1
            trace.append((list(word),observations))
        for a,value in reversed(inverse):
            if pulse(a) != -value:
                raise ValueError("bad inverse")
        self.work['match'] += 2
        return supported(rows), trace
