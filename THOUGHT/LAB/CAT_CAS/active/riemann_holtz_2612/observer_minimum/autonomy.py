"""Final predicate propagation and stackless residual evaluation.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: autonomous_question
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: single requested coordinate. Table construction is charged.
REPRO: python3 -B -W error autonomy_check.py --verify
"""


def zeros(w, i):
    # Address i is zero in alternating runs of 2**i assignments.
    return ((1 << (1 << w))-1) // ((1 << (1 << i))+1)


def pull(w, t, s, target=0, fault=False):
    """Bit x of row q asks the question at hypothetical state (q,x)."""
    ones = (1 << (1 << w))-1
    if target < w:
        rows = [ones ^ zeros(w, target)] * 120
    else:
        rows = [ones if q >> (target-w) & 1 else 0 for q in range(120)]
    for r in reversed(range(t)):
        a, b, flip = (s.gR0, s.gR1, s.nlR) if r % 2 else (s.gL0, s.gL1, s.nlL)
        for i in range(w) if r % 2 else reversed(range(w)):
            stride = 1 << i
            lo = zeros(w, i)
            hi = ones ^ lo
            before = []
            for q in range(120):
                u, v = s.mul[q][a], s.mul[q][b]
                left = rows[u] >> stride if flip[q if fault else u] else rows[u]
                right = rows[v] << stride if flip[q if fault else v] else rows[v]
                before.append((left & lo) | (right & hi))
            rows = before
    return rows[s.id_elem]


def compile_order(w, truth, reverse):
    """Merge equal or opposite functions by interning pairs of child labels."""
    if w % 2:
        raise ValueError('paired schedule requires even width')
    raw = truth.to_bytes((2**w+7)//8, 'little')
    labels = []
    for index in range(1 << w):
        x = 0
        for i in range(w):
            x |= ((index >> (w-1-i)) & 1) << (i ^ reverse)
        labels.append(raw[x >> 3] >> (x & 7) & 1)
    levels = []
    while len(labels) > 1:
        ids, parents = {}, []
        for i in range(0, len(labels), 2):
            a, b = labels[i], labels[i+1]
            sign = a & 1
            key = (a ^ sign, b ^ sign)
            node = ids.setdefault(key, len(ids))
            parents.append(2*node + sign)
        levels.append(tuple(ids))
        labels = parents
    return labels[0], tuple(reversed(levels))


def evaluate(x, tables, bank, broken=False):
    # d chooses the first address of each pair. The second uses its complement.
    # There is no saved d. The same toggle recovers the table at odd depths.
    label = tables[bank[0]][0]
    for i in range(len(x)):
        edge = tables[bank[0] ^ (i & 1)][1][i][label >> 1]
        label = edge[x[(i & ~1) + bank[0]]] ^ (label & 1)
        if not broken or i+1 < len(x):
            bank[0] ^= 1
    return label


def fixed(x, table):
    label, levels = table
    for i in range(len(x)):
        label = levels[i][label >> 1][x[i]] ^ (label & 1)
    return label


def costs(table):
    root, levels = table
    widths = [len(level) for level in levels]
    bits = [(n-1).bit_length()+1 for n in widths] + [1]
    # Fixed-width child labels per layer. Offsets and sizes excluded.
    edges = sum(2*widths[i]*bits[i+1] for i in range(len(widths)))
    return dict(nodes=widths, label_bits=max(bits), packed_bits=edges+bits[0])
