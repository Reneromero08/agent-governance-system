"""Build candidate panels realizing all high/low profiles in a binary inquiry.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from hashlib import sha256

from invent import binary_instruments, completions, distinguish, project, spectrum
from panels import HOME, check, digest, encode, journal, read, seal, source_hashes
from worlds import FIRST, wins

PIN = "892afffd50415b1e66ef4f2af5edef0ae14781d80f6a7836e6472182e882d68d"


def panel(n, weak):
    """Start with a balanced parity split. Exchange two entries of opposite sign."""
    limit = (1 << n)-1
    if not 3 <= n or not 0 <= weak <= limit:
        raise ValueError("Expected a subset of three or more axes")
    if weak == 0:
        test = 3
    elif weak == limit:
        test = 7
    else:
        high = limit ^ weak
        test = (weak & -weak) | (high & -high)
    signs = [(x & test).bit_count() % 2 for x in range(1 << n)]
    signs[0], signs[weak] = signs[weak], signs[0]
    return test, signs


def tail(n, axis, test, weak):
    """Choose n-2 final linear tests. Each is constant on the swapped pair."""
    span = {0, axis, test, axis ^ test}
    out = []
    for mask in range(1, 1 << n):
        if mask in span or (mask & weak).bit_count() % 2:
            continue
        out.append(mask)
        span.update([x ^ mask for x in span])
        if len(out) == n-2:
            break
    check(len(span) == 1 << n and len(out) == n-2, "No separating continuation")
    return out


def realize(n):
    size = 1 << n
    receipt = sha256()
    for weak in range(size):
        test, signs = panel(n, weak)
        check(sum(signs) == size//2, "Biased middle split")
        paths, scripts = [], []
        for i in range(n):
            extra = tail(n, 1 << i, test, weak)
            scripts.append(extra)
            branches = [0]*4
            observed = set()
            for x, b in enumerate(signs):
                branch = 2*((x >> i) & 1)+b
                branches[branch] += 1
                word = branch
                for mask in extra:
                    word = 2*word + ((x & mask).bit_count() % 2)
                observed.add(word)
            # No later adaptive rule can exceed this prefix bound.
            bound = sum(min(size//4, count) for count in branches)
            check(len(observed) == bound, "Actual questions failed to attain the upper bound")
            paths.append(len(observed))
        check(paths == [size-2*((weak >> i) & 1) for i in range(n)], "Profile changed")
        receipt.update(journal([[weak, signs, scripts, paths]]))
    return receipt.hexdigest()


def reconstruct(n, populations):
    # Only histograms are exposed to the unidentified model solver.
    observations = [project(c, n) for c in populations]
    check(observations[0] == observations[1], "A deletion reveals the family")
    fits = list(completions(observations[0]))
    check(sorted(fits) == sorted(populations), "Unexpected compatible population")
    full = (1 << n)-1
    menus = distinguish(fits, n)
    check(menus == [full], "Smaller experiment worked")
    outcomes = [spectrum(c, n) for c in populations]
    possible = 1 << (2*n-1)
    expected = [possible-(1 << (n-k)) for k in range(1, n)]
    check(outcomes == [expected+[possible-2], expected+[possible]], "Price spectrum changed")
    return dict(dimension=n, compatible=len(fits), only_menu=menus[0], capacity=outcomes,
                possible=possible, entries=sum(map(len, observations[0])),
                supports=[[x for x, count in enumerate(c) if count] for c in fits])


def recorded():
    source = read("worlds.json")
    groups = ((23, 30, 54, 86), (60, 53, 29, 27))
    populations, tables = [], []
    for boards in groups:
        counts = [0]*8
        table = []
        for b in boards:
            check(str(b) in source["projections"]["middle"], "Not a recorded mask")
            points = [wins(a, (b,), FIRST) for a in FIRST]
            check(set(points) <= {6, 8}, "Unexpected score")
            counts[sum((v == 8) << i for i, v in enumerate(points))] += 1
            table.append(points)
        populations.append(counts)
        tables.append(table)
    data = reconstruct(3, populations)
    observations = project(populations[0], 3)
    bits = binary_instruments(list(completions(observations)))
    check(bits == [105, 150], "Other distinguishing bit")
    return dict(**data, columns=groups, tables=tables, observations=observations, binary=bits)


def verify(write=False):
    check(digest("GENERATE.md") == PIN, "Changed design")
    real = recorded()
    synthetic = []
    for n in range(3, 11):
        receipt = realize(n)
        populations = [[int(x.bit_count() % 2 == b) for x in range(1 << n)] for b in range(2)]
        synthetic.append(dict(**reconstruct(n, populations), receipt=receipt))
    hashes = source_hashes(HOME, ["worlds.json", "GENERATE.md", "invent.py", "generate_worlds.py"])
    record = dict(hashes=hashes, recorded=real, synthetic=synthetic)
    seal("generated.json", encode(record), write)
    print("Invented", real["binary"], "checked", len(synthetic), "dimensions", digest("generated.json"))
    return record
