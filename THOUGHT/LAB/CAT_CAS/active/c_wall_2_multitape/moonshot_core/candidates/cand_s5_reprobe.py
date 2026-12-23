"""A late address chosen by four answers. No compiled answer table.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_reprobe
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error core_wall2_harness.py candidates/cand_s5_reprobe.py
"""
# Column i of the last three masks is the binary expansion of i+1.
MASKS = (0, 85, 102, 120)


def encode(x, bank):
    bank[0] ^= 1
    u = sum(x[i] << i for i in range(7)) ^ (bank[0] << 4)
    v = u ^ MASKS[(u >> 4) & 3]
    return (v & 15) | ((v >> 2) & 16)


def origin(label, bank):
    return (label & 15) | ((label & 16) << 2) | (bank[0] << 4)


def run(row, t, s5):
    q = s5.id_elem
    w = len(row)
    for r in range(t):
        step = s5.step_rl if r & 1 else s5.step_lr
        for i in (range(w-1, -1, -1) if r & 1 else range(w)):
            q, row[i] = step(q, row[i])
    return q


def address(bits):
    a, b, c, d = bits
    return ((b ^ a) | ((c ^ a) << 1) | ((d ^ a) << 2))-1


def select(x, base, bits):
    i = address(bits)
    if i < 0:
        return bits[0]
    return bits[0] ^ x[i] ^ ((base >> i) & 1)


def question(x, t, s5, bank):
    # One reusable row, four suffix scans. Only bit zero is requested.
    label = encode(x, bank)
    base = origin(label, bank)
    bits = []
    row = [0]*len(x)
    for mask in MASKS:
        for i in range(len(x)):
            row[i] = ((base ^ mask) >> i) & 1 if i < 7 else x[i]
        run(row, t, s5)
        bits.append(row[0])
    ans = select(x, base, bits)
    bank[0] ^= 1
    return ans


def charge(w, t, copies):
    # One dirty bit, row(s), head(s), indices, group labels and selector.
    return 1 + copies*(w+7) + 6*max(w, t, 7).bit_length() + 48


def full(x, t, s5, meter, bank):
    w = len(x)
    if w < 7:
        raise ValueError("the seven-address cut needs at least seven cells")
    reserve = charge(w, t, 4)
    meter.alloc_reg(reserve)
    label = encode(x, bank)
    base = origin(label, bank)
    rows = [[0]*w for _ in MASKS]
    for i in range(7, w):
        bit = x[i]
        for row in rows:
            row[i] = bit
    heads = []
    for mask, row in zip(MASKS, rows):
        for i in range(7):
            row[i] = ((base ^ mask) >> i) & 1
        heads.append(run(row, t, s5))
    q = 0
    for j in range(7):
        q |= select(x, base, [(v >> j) & 1 for v in heads]) << j
    out = tuple(select(x, base, [row[i] for row in rows]) for i in range(w))
    bank[0] ^= 1
    meter.free_reg(reserve)
    return q, out


def solve_balanced_s5_pingpong(init_bits, t_sweeps, s5, meter):
    return full(init_bits, t_sweeps, s5, meter, [0])
