"""A crossing transcript certificate, independent of a performance benchmark.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B tensor_workspace.py --check
MOONSHOT_BRANCH: tensor_workspace
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite tests of a necessary condition, not a solver
Research-Gate: diagnostic proof checks only
CONSTRUCTION INPUTS: bank width, bit alphabet, dirty width, local transition.
VERIFICATION INPUTS: equality relation, full dirty endpoints, immutable S5 oracle.
"""
import hashlib
import json
import sys
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "moonshot_core"
sys.path.insert(0, str(CORE))
from core_wall2_harness import oracle_balanced_s5_pingpong

OUT = HERE / "tensor_workspace.json"


def require(pred, msg):
    if not pred:
        raise ValueError(msg)


def start(z, mask):
    # Logical ports: input head, column, phase, two data bits, verdict, dirty.
    return (0, 0, "scan", 0, 0, 1, z ^ mask)


def step(s, x, n, mask):
    """One input read. No access to adjacent input symbols or the initial seed."""
    h, j, pc, a, b, ok, dirty = s
    if pc == "out":
        h, pc = h - 1, "in"
    elif pc == "in":
        h, pc = h + 1, "scan"
    elif pc == "back":
        h -= 1
        if h == 0:
            pc = "scan"
    else:
        bank, col = divmod(h, n)
        if col == j:
            if bank == 0:
                a = x
            elif bank == 1:
                b = x
            else:
                ok &= int(x == (a if bank == 2 else b))
        if h == 4*n - 1:
            if j == n-1:
                return (ok, dirty ^ mask)
            j, h, pc = j + 1, h - 1, "back"
        else:
            if h == n-1 and j == 0 and (a ^ (dirty & 1)):
                pc = "out"
            h += 1
    return (h, j, pc, a, b, ok, dirty)


def run(words, seed, n, mask):
    """Direct trajectory. All logs here are outside the transition function."""
    s = start(seed, mask)
    route, links, reads = [0], [], Counter()
    physical = [[] for _ in range(4*n-1)]
    while len(s) > 2:
        h = s[0]
        reads[h] += 1
        x = (words[h//n] >> (h % n)) & 1
        s = step(s, x, n, mask)
        if len(s) > 2:
            require(abs(h - s[0]) == 1, "nonlocal head movement")
            physical[min(h, s[0])].append(s[1:])
        if len(s) > 2 and s[0]//n != route[-1]:
            links.append(s)
            route.append(s[0]//n)
    return s, tuple(route), tuple(links), sum(reads.values()), len(reads), physical


def visit(state, word, n, mask):
    """A local factor. Only the current bank's symbol table is available."""
    bank = state[0]//n
    while len(state) > 2 and state[0]//n == bank:
        state = step(state, (word >> (state[0] % n)) & 1, n, mask)
    return state


def contract(n, mask, omit=False):
    # Generate every outgoing wire from the local table. A revisit must match
    # the same bank label. Count multiplicities rather than OR-ing the paths.
    entries = Counter()
    for z in range(mask+1):
        stack = [(start(z, mask), (None,)*4, (0,))]
        while stack:
            state, labels, route = stack.pop()
            i = route[-1]
            choices = range(1 << n) if labels[i] is None else [labels[i]]
            for word in choices:
                out = visit(state, word, n, mask)
                new = labels[:i] + (word,) + labels[i+1:]
                if len(out) == 2:
                    entries[new, z, out, route] += 1
                    continue
                variants = [out]
                if omit and len(route) == 1:
                    # Leave the saved first bit unconstrained at the receiver.
                    variants.append(out[:3] + (out[3] ^ 1,) + out[4:])
                for t in variants:
                    stack.append((t, new, route + (t[0]//n,)))
    return entries


def prefix_code(messages, size):
    # A separate end marker makes each cut transcript self delimiting.
    require(all(len(set(t)) == len(t) for t in messages), "repeated configuration")
    return sum(Fraction(1, (size+1)**(len(t)+1)) for t in messages) <= 1


def witness(n, d):
    mask = (1 << d)-1
    width = (4*n)*n*4*8*(1 << d)
    entries, routes = Counter(), Counter()
    cuts = [set(), set()]
    physical_codes = [set() for _ in range(4*n-1)]
    worst = Counter()
    erased = 0
    for words in product(range(1 << n), repeat=4):
        target = int(words[:2] == words[2:])
        for z in range(mask+1):
            out, route, links, reads, distinct, physical = run(words, z, n, mask)
            require(out == (target, z), "wrong answer or changed tape")
            require(distinct == 4*n, "skipped cell")
            require(len(links) <= 3 + 2*(reads-distinct), "unpaid revisit")
            erased += int((out[1] & ~1) != z)
            entries[words, z, out, route] += 1
            worst["reads"] = max(worst["reads"], reads)
            worst["switches"] = max(worst["switches"], len(links))
            if not target:
                continue
            require(sum(map(len, physical)) == reads-1, "move accounting")
            for t, seq in enumerate(physical, 1):
                # Condition on the values of all unsplit equality pairs.
                fixed = tuple((words[i//n] >> (i % n)) & 1 for i in range(2*n)
                              if not i < t <= i+2*n)
                key = (fixed, tuple(seq))
                require(key not in physical_codes[t-1], "physical cut alias")
                physical_codes[t-1].add(key)
            routes[route] += 1
            for group, seen in zip(({0, 1}, {0, 3}), cuts):
                msg = tuple(link for i, j, link in zip(route[:-1], route[1:], links)
                            if (i in group) != (j in group))
                # Final dirty port is at bank 3. In the second cut both
                # ports are on the same side, so fix z to zero for that cut.
                if 3 not in group or z == 0:
                    require(msg not in seen, "cut alias")
                    seen.add(msg)
    require(len(routes) == 2, "missing adaptive order")
    require([len(t) for t in cuts] == [1 << (2*n+d), 1 << (2*n)], "coverage")
    require(all(prefix_code(t, width) for t in cuts), "prefix budget")
    require(sum(min(t,4*n-t) for t in range(1,4*n)) == 4*n*n, "area")
    for t, code in enumerate(physical_codes, 1):
        masses = Counter()
        for fixed, seq in code:
            require(len(fixed) + min(t,4*n-t) == 2*n, "pair separation")
            masses[fixed] += Fraction(1, (width//(4*n)+1)**(len(seq)+1))
        require(max(masses.values()) <= 1, "physical prefix budget")
    require(2*erased == sum(entries.values()) if d else erased == 0, "erase control")
    local = contract(n, mask)
    require(entries == local, "local product and trajectory differ")
    damaged = contract(n, mask, True)
    spurious = sum(v for (x, z, (ok, r), _), v in damaged.items()
                   if ok and (x[:2] != x[2:] or z != r))
    require(spurious > 0, "control deletion not detected")
    return dict(n=n, d=d, runs=len(entries), port_states=width,
                max_reads=worst["reads"], max_moves=worst["reads"]-1,
                max_rereads=worst["reads"]-4*n, max_switches=worst["switches"],
                accepted_per_route={"".join(map(str, r)): v for r,v in routes.items()},
                cut_messages=[len(t) for t in cuts], false_accepts_without_bit=spurious,
                wrong_returns_after_erase=erased,
                relation_sha256=hashlib.sha256(repr(sorted(entries.items())).encode()).hexdigest())


def gf2(rows):
    basis = {}
    for row in rows:
        while row:
            i = row.bit_length()
            if i not in basis:
                basis[i] = row
                break
            row ^= basis[i]
    return len(basis)


def s5(w):
    half = w//2
    words = list(product(range(2), repeat=half))
    rows = []
    for x in words:
        row = 0
        for y in words:
            _, tape = oracle_balanced_s5_pingpong(x+y, w)
            row = (row << 1) | tape[0]
        rows.append(row)
    rank = gf2(rows)
    require(rank <= len(set(rows)) <= len(words), "matrix dimensions")
    return dict(w=w, T=w*w, inputs=1 << w, mod2_rank=rank,
                rank_bits=(rank-1).bit_length(), distinct_rows=len(set(rows)),
                matrix_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest())


def result():
    # The two separate route maxima cover every cut, yet each route has
    # zero capacity on one of the two joint cuts.
    for n in (1, 2, 3):
        def crossing(edges, mask):
            return n * sum(((mask >> i) ^ (mask >> j)) & 1 for i, j in edges)
        sides = [((0,1),(2,3)), ((0,3),(1,2))]
        for mask in (1, 2, 4, 8, 3, 9, 5):
            require(max(crossing(e, mask) for e in sides) >=
                    crossing(((0,2),(1,3)), mask), "single cut")
        require(sum(1 << min(crossing(e, m) for m in (3, 9))
                    for e in sides) < 1 << (2*n), "joint cut")
    return dict(core_sha256=hashlib.sha256((CORE / "core_wall2_harness.py").read_bytes()).hexdigest(),
                machines=[witness(n,d) for n in (1,2,3) for d in range(3)],
                final_bit=[s5(w) for w in range(4,17,2)])


if __name__ == "__main__":
    require(sys.argv[1:] in (["--check"], ["--record"]), "use --check or --record")
    data = result()
    encoded = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if sys.argv[1:] == ["--record"]:
        with OUT.open("x", encoding="ascii") as file:
            file.write(encoded)
    else:
        require(OUT.read_text(encoding="ascii") == encoded, "receipt mismatch")
    print("exact runs", sum(m["runs"] for m in data["machines"]))
    print("width, GF(2) rank, distinct rows",
          [(m["w"], m["mod2_rank"], m["distinct_rows"]) for m in data["final_bit"]])
