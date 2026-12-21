"""Induce equations on opaque commands, then factor the delay relation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_rotor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning context substitutions and recursively factoring actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim
"""
from collections import Counter, deque


def learn(n, meter, transport=True):
    ids = range(n)
    table, level = {}, {}
    cost = Counter()
    for a in ids:
        assert meter((a,)) == 1 and meter((a,a)) == 0
        table[a,a] = a
        level[a,a] = 0
    uses = [set() for _ in ids]
    queue = deque()

    def put(a,b,c,depth):
        if (a,b) in table:
            assert table[a,b] == c
            return
        table[a,b] = c
        level[a,b] = depth
        if c is None:
            return
        cost['inferred' if depth else 'observed'] += 1
        for u in (a,b,c):
            uses[u].add((a,b))
        queue.append((a,b))
        if transport and a != c:
            # a (a b a) a = b
            put(a,c,b,depth+1)

    def apply(j,a,b):
        cost['attempts'] += 1
        c = table[a,b]
        x,y,z = (table.get((j,i)) for i in (a,b,c))
        if None not in (x,y,z) and (x,y) not in table:
            put(x,y,z,1+max(level[j,a],level[j,b],level[j,c],level[a,b]))

    for a in ids:
        for b in ids:
            if (a,b) in table:
                continue
            prefix = (a,b,a)
            h = meter(prefix)
            if h == 1:
                candidates = [b]+[x for x in ids if x != b and x != a]
                for c in candidates:
                    if meter(prefix+(c,)) == 0:
                        put(a,b,c,0)
                        break
                else:
                    raise ValueError('height one with no known name')
            else:
                assert h == 3
                put(a,b,None,0)
            while queue:
                j,u = queue.popleft()
                if transport:
                    for x in ids:
                        apply(x,j,u)
                    for x,y in sorted(uses[u]):
                        apply(j,x,y)
    cost['max_derivation'] = max(level.values())
    cost['cells'] = len(table)
    return table,cost


def factor(table,n):
    # A delay that cannot pass a letter must wait for it to be removed,
    # or the two letters have to occupy the same irreducible block.
    reach = [{b for b in range(n) if table[a,b] is None} | {a}
             for a in range(n)]
    for v in range(n):
        for s in reach:
            if v in s:
                s.update(reach[v])
    blocks = []
    pending = set(range(n))
    while pending:
        layer = []
        for i in sorted(pending):
            group = reach[i] & pending
            if all((reach[j] & pending) == group for j in group) and i == min(group):
                layer.append(sorted(group))
        if not layer:
            raise ValueError('unfactored')
        for group in layer:
            for a in group:
                assert all(a == b or table[a,b] is None for b in group)
                outside = pending.difference(group)
                assert all(table[a,b] in outside for b in outside)
            pending.difference_update(group)
        blocks.append(layer)
    return blocks


class Compiler:
    def __init__(self,table,n):
        self.table = table
        self.layers = factor(table,n)
        self.blocks = [g for layer in self.layers for g in layer]
        self.rank = {a:i for i,g in enumerate(self.blocks) for a in g}
        self.free = set()
        for i,g in enumerate(self.blocks):
            if len(g)>1:
                assert all(table[a,b] == b for a in g for b in range(n)
                           if self.rank[b] > i)
                self.free.add(i)

    def run(self,word,mode='live'):
        # Read the existing normal word from its right end. The next
        # letter's destination can itself change after each substitution.
        stacks = [[] for _ in self.blocks]
        work = Counter()
        maximum = size = 0
        for b in word:
            i = edits = 0
            while i < self.rank[b]:
                if stacks[i] and i not in self.free:
                    a = stacks[i][-1]
                    c = self.table[a,b]
                    assert c is not None and self.rank[c]>i
                    work['lookups'] += 1
                    if c != b and mode != 'alias':
                        edits += 1
                        b = c
                i += 1
            work['visits'] += i+1
            maximum = max(maximum,edits)
            work['changes'] += edits
            target = stacks[i]
            if target and target[-1] == b:
                target.pop()
                size -= 1
            else:
                target.append(b)
                size += 1
            work['peak'] = max(work['peak'],size)
        assert work['visits'] <= 20_000_000
        work['deepest'] = maximum
        return tuple(x for s in reversed(stacks) for x in s),work


def reduce_fixed(word,table=None):
    # Erase a pair only across letters which are certified unchanged.
    out = []
    comparisons = 0
    for x in word:
        for i in range(len(out)-1,-1,-1):
            comparisons += 1
            y = out[i]
            if x == y:
                out.pop(i)
                break
            if table is None or table[x,y] != y:
                out.append(x)
                break
        else:
            out.append(x)
    return tuple(out),comparisons
