"""Row-free column regeneration with a self-routed dirty group action.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B core_wall2_harness.py candidates/cand_s5_feedback.py
MOONSHOT_BRANCH: dirty_feedback
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
Research-Gate: diagnostic negative transfer with all sweep heads charged
CONSTRUCTION INPUTS: source, S5 transitions, public dimensions and arbitrary bank
VERIFICATION INPUTS: complete oracle output and original seed
"""


# Constant program data for the immutable S5 law. Re-derived by the audit.
LABELS = ((96,24,57,102), (33,24,18,9), (48,18,44,75), (30,9,57,102))


def tables(group):
    # Each tuple gives 2 predictions and 2 right corrections.
    mul = group.mul
    labels = []
    for side, gens in enumerate(((group.gL0,group.gL1),(group.gR0,group.gR1))):
        back = tuple(mul[g].index(group.id_elem) for g in gens)
        for a,b in ((back,gens),(gens,back)):
            labels.append((a[0],a[1],mul[b[0]][a[1]],mul[b[1]][a[0]]))
    return tuple(labels)


def reserve(w,t,mode):
    # One live S5 state per sweep. Counters, scratch, PC and answer head.
    base = 7*t + 6*max(w,t,1).bit_length() + 56 + 12
    # Base includes one bit for plain signal or fixed tag.
    return base + (0 if mode == 'plain' else 3 if mode == 'single' else 5)


def column(heads, depth, direction, x, bank, mul, labels, flips, mode, observe):
    key = x ^ (bank[0] & 1)
    r = 0
    for j in range(depth):
        side = j & 1
        same = side == direction
        ops = labels[2*side + same]
        q = heads[j]
        # The first generator is addressed by the current dirty bits.
        guess = (bank[0] >> 1) & 1
        p = mul[q][ops[guess]]
        repair = key ^ (bank[0] & 1) ^ guess
        if repair and mode != 'no_repair':
            p = mul[p][ops[2+guess]]
        heads[j] = p
        post = p if same else q
        flip = flips[side][post]
        if observe is not None:
            observe(bank[0],guess,repair,post,flip,r)
        if flip and mode != 'freeze':
            a = 0 if mode == 'single' else post & 1
            bank[0] = (1 + 2*a - bank[0]) & 7
            if mode != 'single':
                r = (a - r) & 3
    y = key ^ (bank[0] & 1)
    e = x ^ y
    if observe is not None:
        observe.close(depth,direction,x,key,y,bank[0],r)
    if mode == 'forget':
        r = 0
    delta = bank[0] - e - 2*r
    bank[0] = (-delta if e else delta) & 7
    if observe is not None:
        observe.restored(bank[0])
    return y


def stream(x,t,group,bank,mode,answer,observe):
    mul, labels = group.mul, LABELS
    flips = group.nlL,group.nlR
    heads = [group.id_elem]*t
    for scan in range(t+int(t%2 == 0)):
        direction = scan & 1
        if scan < t:
            heads[scan] = answer[0]
        depth = min(scan+1,t)
        for i in (range(len(x)-1,-1,-1) if direction else range(len(x))):
            bit = x[i]
            if mode == 'plain':
                for j in range(depth):
                    side = j & 1
                    same = side == direction
                    q = heads[j]
                    p = mul[q][labels[2*side + same][bit]]
                    heads[j] = p
                    bit ^= flips[side][p if same else q]
            else:
                bit = column(heads,depth,direction,bit,bank,mul,labels,flips,mode,observe)
            if depth == t and not direction:
                yield bit
        if scan < t:
            answer[0] = heads[scan]


def evaluate(x,t,group,meter,bank,mode='live',observe=None):
    bits = reserve(len(x),t,mode)
    meter.alloc_reg(bits)
    answer = [group.id_elem]
    out = tuple(stream(x,t,group,bank,mode,answer,observe))
    meter.free_reg(bits)
    return answer[0],out


def solve_balanced_s5_pingpong(init_bits,t_sweeps,s5,meter):
    return evaluate(init_bits,t_sweeps,s5,meter,[0])
