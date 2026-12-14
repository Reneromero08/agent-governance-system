"""DeepSeek's code-only alternative. Formatted by ast.unparse, same AST.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compare247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
import sys, json

def discover(width, initial, ask):
    U = (1 << width) - 1
    n = len(initial)
    obs = [{0: bool(x)} for x in initial]
    trace = []
    actions = set()

    def note(r, m):
        v = obs[r][m]
        for i in range(width):
            o = m ^ 1 << i
            if o in obs[r] and obs[r][o] != v:
                actions.add(i)

    def q(r, m):
        d = obs[r]
        if m in d:
            return d[m]
        v = bool(ask(r, m))
        d[m] = v
        trace.append([r, m, int(v)])
        note(r, m)
        return v
    unresolved = [r for r in range(n) if not initial[r]]
    clear = [r for r in range(n) if initial[r]]
    singles = [1 << i for i in range(width)]
    loo = [U ^ 1 << i for i in range(width)]
    for r in unresolved:
        for m in singles:
            q(r, m)
        q(r, U)
        for m in loo:
            q(r, m)
    for r in clear:
        if not q(r, U):
            for m in singles:
                q(r, m)
            for m in loo:
                q(r, m)
    for r in unresolved:
        if obs[r].get(U, True):
            continue
        cand = []
        for m, v in obs[r].items():
            if m and v:
                missing = [i for i in range(width) if m >> i & 1 and i not in actions and (m ^ 1 << i not in obs[r])]
                if missing:
                    cand.append((m.bit_count(), m, missing))
        if cand:
            cand.sort()
            M = cand[0][1]
            for i in cand[0][2]:
                q(r, M ^ 1 << i)
    A = sorted(actions)
    sub = [0]
    if len(A) <= 8:
        for i in A:
            b = 1 << i
            sub += [m | b for m in sub]
        for r in unresolved:
            for m in sub:
                q(r, m)
        domain = sub
        qms = [m for m in sub if m]
    else:
        common = set(obs[unresolved[0]].keys()) if unresolved else set()
        for r in unresolved[1:]:
            common &= set(obs[r].keys())
        domain = sorted(common)
        qms = [m for m in domain if m]
    if not unresolved:
        tree = {'recommend': None}
    else:
        pats = []
        minsets = []
        seen = set()
        for r in unresolved:
            pat = tuple((1 if obs[r].get(m, False) else 0 for m in qms))
            if pat in seen:
                continue
            seen.add(pat)
            tm = [m for m in domain if obs[r].get(m, False)]
            if tm:
                mn = min((x.bit_count() for x in tm))
                ms = frozenset((x for x in tm if x.bit_count() == mn))
            else:
                ms = frozenset([None])
            pats.append(pat)
            minsets.append(ms)
        P = len(pats)
        fullm = (1 << P) - 1
        comp = {}
        for i, ms in enumerate(minsets):
            for a in ms:
                comp[a] = comp.get(a, 0) | 1 << i
        alist = sorted(comp, key=lambda a: (a is None, 0 if a is None else a.bit_count(), 0 if a is None else a))
        lc = {}

        def leaf(S):
            if S not in lc:
                lc[S] = next(((True, a) for a in alist if S & (fullm ^ comp[a]) == 0), (False, None))
            return lc[S]
        qbits = []
        for j, m in enumerate(qms):
            b = sum((1 << i for i, p in enumerate(pats) if p[j]))
            if b and b != fullm:
                qbits.append((m, b))
        fail = {}
        succ = {}

        def build(S, d):
            if S in succ and succ[S][0] <= d:
                return succ[S][1]
            ok, a = leaf(S)
            if ok:
                node = {'recommend': a}
                succ[S] = (0, node)
                return node
            if d <= 0 or fail.get(S, -1) >= d:
                return None
            seenp = set()
            splits = []
            for m, b in qbits:
                y = S & b
                if not y or y == S:
                    continue
                no = S ^ y
                key = (y, no) if y < no else (no, y)
                if key in seenp:
                    continue
                seenp.add(key)
                splits.append((max(y.bit_count(), no.bit_count()), m, y, no))
            splits.sort(key=lambda t: t[0])
            for _, m, y, no in splits:
                yn = build(y, d - 1)
                if yn is None:
                    continue
                nn = build(no, d - 1)
                if nn is None:
                    continue
                node = {'ask': m, 'yes': yn, 'no': nn}
                succ[S] = (d, node)
                return node
            if fail.get(S, -1) < d:
                fail[S] = d
            return None
        root = fullm
        tree = None
        for d in range(P + 2):
            tree = build(root, d)
            if tree is not None:
                break
        if tree is None:
            tree = {'recommend': None}
    reversal = None
    for r, d in enumerate(obs):
        ts = [m for m, v in d.items() if v]
        fs = [m for m, v in d.items() if not v]
        pr = next(((s, l) for s in ts for l in fs if s != l and s & l == s), None)
        if pr:
            reversal = [r, pr[0], pr[1]]
            break
    crossing = None
    for r1 in range(n):
        d1 = obs[r1]
        for r2 in range(r1 + 1, n):
            d2 = obs[r2]
            ma = mb = None
            for m, v1 in d1.items():
                v2 = d2.get(m)
                if v2 is not None and v2 != v1:
                    if v1 and ma is None:
                        ma = m
                    if not v1 and mb is None:
                        mb = m
                    if ma is not None and mb is not None:
                        break
            if ma is not None and mb is not None:
                crossing = [r1, r2, ma, mb]
                break
        if crossing:
            break
    return {'actions': A, 'trace': trace, 'reversal': reversal, 'crossing': crossing, 'tree': tree}

def main():
    width, initial = json.loads(sys.stdin.readline())

    def ask(row, mask):
        print(f'[{row},{mask}]', flush=True)
        return bool(json.loads(input()))
    print(json.dumps(discover(width, initial, ask)))
if __name__ == '__main__':
    main()
