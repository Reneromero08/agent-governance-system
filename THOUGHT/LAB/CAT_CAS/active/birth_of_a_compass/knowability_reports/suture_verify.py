"""Verify access against every replacement, including unchosen transmissions.

FRAME: readout
OFF-FRAME: anonymous streaming syntax repair on two software parsers
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_suture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use corrections as experiments behind an earlier failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software syntax channels, no hardware claim
"""
from collections import Counter
from itertools import combinations
from suture import mismatch
from geometry import move


def sources(routes):
    return [set(col) for col in zip(*routes, strict=True)]


def access(bench, ids):
    routes = [bench.routes[r] for r in ids]
    cols = sources(routes)
    n = bench.n
    # Every preceding position must have a constant bit on all possible
    # origins. The equations close transitively, including unused slots.
    components = list(range(n))
    out = []
    for j, group in enumerate(cols):
        cut = {pair for pair in combinations(sorted(group), 2)
               if components[pair[0]] != components[pair[1]]}
        # Independent replay. Every payload with a single common prefix
        # has exactly one possible safe prefix of predictions.
        brute = set()
        for x in bench.words:
            if all(len({x[i] for i in c}) == 1 for c in cols[:j]):
                brute.update((a, b) for a, b in combinations(sorted(group), 2)
                             if x[a] != x[b])
        assert cut == brute
        out.append(cut)
        merged = {components[i] for i in group}
        components = [min(merged) if i in merged else i for i in components]
    return out


def link(bench, before, ids, old_error, x, y):
    if old_error == bench.n:
        return None
    after = access(bench, ids)
    for j in range(bench.n):
        possible = {bench.routing[x][i][j] for i in ids}
        if j > old_error:
            for a, b in sorted(after[j]-before[j]):
                if x[a] == x[b]:
                    continue
                u, v = [min(i for i in ids if bench.routes[i][j] == z) for z in (a, b)]
                w1, w2 = [bench.routing[x][i] for i in (u, v)]
                assert w1[:j] == w2[:j] == y[:j] and w1[j] != w2[j]
                # Even this very question separated this specific pair
                # earlier. Only robust access could have been lost.
                assert bench.errors[w1, y] != bench.errors[w2, y]
                for k in range(j):
                    wrong = y[:k]+(1-y[k],)+y[k+1:]
                    assert bench.errors[w1, wrong] == bench.errors[w2, wrong] == k
                return dict(position=j, slots=[a, b], rivals=[u, v])
        if possible != {y[j]}:
            break
    return None


def verify(bench, mode, result):
    events, traces = result['events'], result['traces']
    assert len(traces) == len(bench.routes)
    observed, depths, refs = {}, [], {}
    bits, closed = [], 0
    for i, trace in enumerate(traces):
        ids = tuple(reversed(range(len(bench.routes))))
        depth = longest = 0
        prefix = []
        for at, e in trace:
            x, y, work, size, loss = events[at]
            x, y = tuple(x), tuple(y)
            assert size == len(ids) and i in ids
            if at not in observed:
                # Recompile with reversed hypothesis storage. Recover the
                # joint optimum independently by trying every prediction.
                assert bench.choose(mode, ids) == ((loss, x, y), work)
                if mode == 'live':
                    costs = []
                    for tx in bench.payloads:
                        freq = Counter(bench.routing[tx][r] for r in ids)
                        for guess in bench.words:
                            buckets = [0]*(bench.n+1)
                            for word, amount in freq.items():
                                buckets[bench.errors[word, guess]] += amount
                            costs.append((sum(c*c for c in buckets), tx, guess))
                    assert min(costs) == (loss, x, y)
                observed[at] = ids
                if prefix:
                    prev, stop = prefix[-1]
                    if prev not in refs:
                        refs[prev] = access(bench, observed[prev])
                    refs_here = link(bench, refs[prev], ids, stop, x, y)
                    if refs_here:
                        refs_here.update(parent=prev, error=stop)
                        result.setdefault('links', {})[str(at)] = refs_here
            assert observed[at] == ids
            depth = depth+1 if str(at) in result.get('links', {}) else 0
            longest = max(depth, longest)
            direct = tuple(x[t] for t in bench.routes[i])
            assert mismatch(direct, y) == e == bench.errors[direct, y]
            bits.append(e)
            ids = tuple(r for r in ids if mismatch(tuple(x[t] for t in bench.routes[r]), y) == e)
            prefix.append((at, e))
        assert ids == (i,)
        for word in bench.words:
            predicted = tuple(word[t] for t in bench.routes[ids[0]])
            actual = tuple(word[t] for t in bench.routes[i])
            assert bench.errors[actual, predicted] == bench.n
            closed += 1
        depths.append(longest)
    assert len(observed) == len(events)
    restored, receipt = move(bytes(bits))
    assert receipt['restored'] and restored == bytes(bits)
    return dict(calls=len(bits), worst=max(map(len, traces)), nodes=len(events),
                payloads=sum(q[2] for q in events), deployed=closed,
                links=len(result.get('links', {})), chains=sum(d >= 2 for d in depths),
                depth={str(d): depths.count(d) for d in sorted(set(depths))})
