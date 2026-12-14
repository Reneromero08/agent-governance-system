"""Map anonymous one-bit responses, counterexamples and minimum remedies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_blind247
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses to proposed changes in allowances
"""
import json
import sys


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def subsets(mask):
    j = mask
    while True:
        yield j
        if not j:
            return
        j = (j - 1) & mask


def spread(seq, limit):
    seq = list(seq)
    if len(seq) <= limit:
        return seq
    if limit == 1:
        return [seq[len(seq) // 2]]
    return [seq[(k * (len(seq) - 1)) // (limit - 1)] for k in range(limit)]


def build_tree(probes, vectors, choices, freq):
    if not vectors:
        return {"recommend": None}
    yes_by_probe = {
        p: frozenset(i for i, v in enumerate(vectors) if v[j])
        for j, p in enumerate(probes)
    }
    all_rows = frozenset(range(len(vectors)))
    memo = {}

    def node(possible):
        if possible in memo:
            return memo[possible]
        order = iter(possible)
        common = set(choices[next(order)])
        for i in order:
            common &= choices[i]
        if common:
            if common == {None}:
                pick = None
            else:
                pick = min(k for k in common if k is not None)
            ans = (0, 0, {"recommend": pick})
            memo[possible] = ans
            return ans
        cost = sum(freq[i] for i in possible)
        best = None
        for p in probes:
            yes = possible & yes_by_probe[p]
            no = possible - yes
            if not yes or not no:
                continue
            a = node(no)
            b = node(yes)
            key = (1 + max(a[0], b[0]), cost + a[1] + b[1], p)
            if best is None or key < best[0]:
                best = (key, (key[0], key[1], {"ask": p, "yes": b[2], "no": a[2]}))
        if best is None:
            raise ValueError("Indistinguishable empirical profiles")
        memo[possible] = best[1]
        return best[1]

    return node(all_rows)[2]


def discover(width, initial, ask):
    n = width
    rows = len(initial)
    universe = (1 << n) - 1
    obs = [dict() for _ in range(rows)]
    for i, value in enumerate(initial):
        if type(value) is not bool:
            raise ValueError("Initial bits are booleans")
        obs[i][0] = value
    trace = []
    cache = {}

    def read(i, mask):
        if type(i) is not int or type(mask) is not int:
            raise ValueError("Request is not integral")
        if not 0 <= i < rows or not 0 <= mask <= universe:
            raise ValueError("Request is outside the finite interface")
        if mask == 0:
            return obs[i][0]
        key = (i, mask)
        if key in cache:
            return cache[key]
        reply = ask(i, mask)
        if type(reply) is not bool:
            raise ValueError("The teacher returns one bit")
        cache[key] = reply
        obs[i][mask] = reply
        trace.append([i, mask, int(reply)])
        return reply

    actions = set()

    def harvest():
        # Record only addresses with two directly observed neighbors that differ.
        for seen in obs:
            for mask, value in list(seen.items()):
                for bit in bits(mask):
                    other = mask ^ bit
                    if other in seen and seen[other] != value:
                        actions.add(bit.bit_length() - 1)

    unresolved = [i for i, value in enumerate(initial) if not value]
    clear = [i for i, value in enumerate(initial) if value]

    # Challenge a small spread of initially clear rows too.
    for r in spread(clear, 4):
        read(r, universe)
        for a in range(n):
            b = 1 << a
            read(r, b)
            read(r, universe ^ b)

    # Broad cheap screen: full request, every singleton, every leave-one-out.
    for r in unresolved:
        read(r, universe)
        for a in range(n):
            b = 1 << a
            read(r, b)
            read(r, universe ^ b)

    harvest()

    # Probe omitted controls on top of clearing singletons.
    for a in range(n):
        b = 1 << a
        hit = [r for r in unresolved if obs[r].get(b) is True]
        for r in spread(hit, 2):
            for c in range(n):
                if c != a:
                    read(r, b | (1 << c))

    # Toggle every bit around one small clearing mask on representative rows.
    groups = {}
    for r in unresolved:
        sig = tuple(sorted(obs[r].items()))
        groups.setdefault(sig, []).append(r)
    reps = []
    for sig in sorted(groups, key=lambda s: (
            min(((0, m.bit_count()) for m, v in s if m and v),
                default=(1, 0)), s)):
        reps.append(groups[sig][0])
    reps = reps[:12]
    for r in reps:
        true_masks = [m for m, v in obs[r].items() if m and v]
        if not true_masks:
            continue
        seed = min(true_masks, key=lambda m: (m.bit_count(), m))
        for a in range(n):
            read(r, seed ^ (1 << a))

    # Bounded combination probes on a few rows, aimed at combination-only keys.
    idle = [r for r in unresolved if not any(obs[r].get(m) for m in obs[r] if m)]
    pair_rows = []
    for r in spread(idle, 4) + spread(unresolved, 2):
        if r not in pair_rows:
            pair_rows.append(r)
    pair_rows = pair_rows[:6]
    for r in pair_rows:
        for a in range(n):
            for b in range(a + 1, n):
                read(r, (1 << a) | (1 << b))
    for r in spread(pair_rows, 2):
        for a in range(n):
            for b in range(a + 1, n):
                for c in range(b + 1, n):
                    read(r, (1 << a) | (1 << b) | (1 << c))

    harvest()
    action_list = sorted(actions)
    active = sum(1 << a for a in action_list)
    probes = sorted(m for m in subsets(active) if m)

    # Direct profiles on the discovered subcube for every initially unresolved row.
    for r in unresolved:
        for mask in probes:
            read(r, mask)
    harvest()
    action_list = sorted(actions)
    active = sum(1 << a for a in action_list)
    probes = sorted(m for m in subsets(active) if m)

    reversal = None
    for r, seen in enumerate(obs):
        items = sorted(seen.items())
        for small, sv in items:
            if not sv:
                continue
            for large, lv in items:
                if lv or small == large:
                    continue
                if not (small & ~large):
                    cand = [r, small, large]
                    if reversal is None or tuple(cand) < tuple(reversal):
                        reversal = cand

    crossing = None
    mask_sets = [set(seen) for seen in obs]
    done = False
    for r1 in range(rows):
        if done:
            break
        d1 = obs[r1]
        for r2 in range(r1 + 1, rows):
            d2 = obs[r2]
            common = mask_sets[r1] & mask_sets[r2]
            a = None
            b = None
            for mask in common:
                v1 = d1[mask]
                v2 = d2[mask]
                if v1 and not v2:
                    if a is None or mask < a:
                        a = mask
                elif v2 and not v1:
                    if b is None or mask < b:
                        b = mask
            if a is not None and b is not None:
                crossing = [r1, r2, a, b]
                done = True
                break

    vectors = []
    choices = []
    freq = []
    index = {}
    for r in unresolved:
        vec = tuple(bool(obs[r][mask]) for mask in probes)
        if vec in index:
            freq[index[vec]] += 1
            continue
        index[vec] = len(vectors)
        vectors.append(vec)
        working = [mask for mask, value in zip(probes, vec) if value]
        if working:
            size = min(mask.bit_count() for mask in working)
            choices.append(frozenset(mask for mask in working
                                     if mask.bit_count() == size))
        else:
            choices.append(frozenset([None]))
        freq.append(1)
    tree = build_tree(probes, vectors, choices, freq)

    return dict(actions=action_list, trace=trace, reversal=reversal,
                crossing=crossing, tree=tree)


if __name__ == "__main__":
    def query(i, mask):
        print(json.dumps([i, mask]), flush=True)
        return json.loads(input())

    width, initial = json.loads(input())
    result = discover(width, initial, query)
    print(json.dumps(result, sort_keys=True), flush=True)
