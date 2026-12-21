"""Induce sensors from conflicts between successful and unsuccessful recipes.

FRAME: readout
OFF-FRAME: bounded discovery in finite anonymous production networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_graft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separating learned applicability from physical access
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from math import gcd


def refine(family, diff):
    """All minimal ways to preserve the old distinctions and separate this pair."""
    assert diff
    keep = {m for m in family if m & diff}
    for m in family:
        if m & diff:
            continue
        bits = diff
        while bits:
            bit = bits & -bits
            bits ^= bit
            keep.add(m | bit)
    result = []
    for m in sorted(keep,key=lambda x:(x.bit_count(),x)):
        if not any(k & m == k for k in result):
            result.append(m)
    return result


def consistent(rows, m):
    table = {}
    for x,y in rows:
        k = m & x
        if k in table and table[k] != y:
            return None
        table[k] = y
    return table


class Researcher:
    def __init__(self, mode, history):
        self.mode = mode
        self.memory = history
        self.rows = []
        self.family = [0]
        if mode == 'direct':
            self.family = [m for m in range(512) if m.bit_count()==3]
            self.prior = history or [1]*len(self.family)

    def record(self,x,hit):
        if self.mode in ('live','cold'):
            for z,b in self.rows:
                if hit != b:
                    self.family = refine(self.family,x^z)
        self.rows.append((x,hit))

    def votes(self):
        for i,m in enumerate(self.family):
            table = consistent(self.rows,m)
            if self.mode == 'direct':
                if table is None:
                    continue
                p = sum(table.values())
                free = 8-len(table)
                if not 0 <= 4-p <= free:
                    continue
                # 840 clears the denominators of 1 through 8.
                fallback = 840*(4-p)//free if free else 0
                yield i,m,self.prior[i],table,fallback
            else:
                assert table is not None
                hits = sum(any(k & m == k for k in old) for old in self.memory)
                yield i,m,1 << (9-m.bit_count()+3*hits),table,420

    def choose(self,menu):
        if self.mode == 'order' or not self.rows:
            return min(menu)
        if self.mode == 'near':
            def score(j):
                x = menu[j]
                best,yes,n = 10,0,0
                for y,b in self.rows:
                    d = (x^y).bit_count()
                    if d < best:
                        best,yes,n = d,0,0
                    if d == best:
                        yes += b
                        n += 1
                return yes/n,-j
            return max(menu,key=score)
        estimates = dict.fromkeys(menu,0)
        for _,m,w,table,fallback in self.votes():
            lookup = {k:840*b for k,b in table.items()}
            for j,x in menu.items():
                estimates[j] += w*lookup.get(m & x,fallback)
        return max(menu,key=lambda j:(estimates[j],-j))

    def export(self):
        if self.mode == 'live':
            return (self.memory+[self.family])[-2:]
        if self.mode == 'direct':
            posterior = [0]*len(self.family)
            for i,_,w,_,_ in self.votes():
                posterior[i] = w
            total = sum(posterior)
            assert total
            next_prior = [total+3*len(posterior)*w for w in posterior]
            common = gcd(*next_prior)
            return [w//common for w in next_prior]
        return []
