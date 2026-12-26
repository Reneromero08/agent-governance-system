"""P0.3. Program projections and exact finite Compass observation contracts."""

from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys
from typing import NamedTuple

if __package__:
    from . import geometry as g, history as h
else:
    import geometry as g
    import history as h


LOW, CELL, DEBT = 1, 2, 4
BOTH = LOW | CELL
COMPASS = Path(__file__).resolve().parents[2] / "CAT_CAS/active/birth_of_a_compass"


def compass():
    """Use the existing Compass decision rule. Restore the legacy import path."""
    old = sys.path[:]
    try:
        sys.path.insert(0, str(COMPASS))
        import compass_policy
        if Path(compass_policy.__file__).resolve() != COMPASS / "compass_policy.py":
            raise ImportError("wrong Compass implementation")
        return compass_policy
    finally:
        sys.path[:] = old


class Projection(NamedTuple):
    program: g.Program
    lanes: int
    classes: bytes       # old state -> new state, initial state remains 0
    decode: bytes        # new state -> original low bit when requested
    frozen: bool         # answer CELL from immutable input


def _candidate(p, question, lanes, frozen, work):
    action = lanes * 21  # retain writes, moves and turns of each active lane
    color = bytes(q & question & LOW for q in range(p.states))
    while True:
        work["rounds"] += 1
        work["refinement_rows"] += 4 * p.states
        palette, mapping, representatives = {}, bytearray(), bytearray()
        for q in range(p.states):
            signature = (color[q], tuple((color[p.code[i]], p.code[i + 1] & action)
                                         for i in range(8 * q, 8 * q + 8, 2)))
            if signature not in palette:
                palette[signature] = len(palette)
                representatives.append(q)
            mapping.append(palette[signature])
        if mapping == color:
            break
        color = bytes(mapping)
    table = bytearray()
    for q in representatives:
        for r in range(4):
            i, j = 8 * q + 2 * r, 8 * q + 2 * (r & lanes)
            work["independence_checks"] += 1
            if (color[p.code[i]] != color[p.code[j]] or
                    (p.code[i + 1] ^ p.code[j + 1]) & action):
                return None
            table.extend((color[p.code[i]], p.code[i + 1] & action))
    return Projection(g.Program(bytes(table)), lanes, color,
                      bytes(q & 1 for q in representatives), frozen)


def project(p, question, work):
    if type(p) is not g.Program or type(question) is not int or not 1 <= question <= BOTH:
        raise ValueError("expected a program and LOW, CELL or BOTH")
    frozen = bool(question & CELL)
    if frozen:
        for i in range(0, len(p.code), 2):
            work["identity_checks"] += 1
            if (p.code[i + 1] ^ (i // 2)) & 1:
                frozen = False
                break
    best = None
    for lanes in range(4):
        if question & CELL and not frozen and not lanes & 1:
            continue
        candidate = _candidate(p, question, lanes, frozen, work)
        if candidate is not None:
            rank = (lanes.bit_count(), candidate.program.states, lanes)
            if best is None or rank < best[0]:
                best = rank, candidate
    return best[1]  # retaining both lanes always works


def prefix(p, left, right, horizon):
    run = h.History(p, left, right, horizon, score=False)
    while run.state.clock + g.BLOCK < horizon:
        run.advance()
    return run


def _cell_values(state, block):
    """Possible (entry cell 0, exit cell 0) pairs for this ordered block."""
    n, ones = state.a.left, state.a.left_ones
    x0 = state.control.x
    x = x0
    first = last = None
    for e in block.events:
        if x == 0:
            if first is None:
                first = e.read & 1
            last = e.write & 1
        if e.left_source == g.EXTERNAL and (x < x0 or (x == x0 and state.a.pending == -1)):
            n -= 1
            ones -= e.read & 1
        x = e.after.x
    if first is not None:
        yield first, last
    else:
        # Started at zero, hence zero belongs to the unexamined left bag.
        if not 0 <= ones <= n or n == 0:
            raise ValueError("missing cell zero")
        if ones < n:
            yield 0, 0
        if ones:
            yield 1, 1


def alternatives(law, state, work, *, decode=None, fixed_cell=None):
    """All terminal words at this public boundary, independent of the checker."""
    n = law.horizon - state.clock
    if not 1 <= n <= g.BLOCK:
        raise ValueError("need a nonempty terminal block")
    rows = {}
    for offer in law.offers(state):
        block = offer.block
        word = sum(e.read << (2 * i) for i, e in enumerate(block.events))
        q = block.after.q
        low = (q & 1) if decode is None else decode[q]
        for incoming, cell in _cell_values(state, block):
            key = word | incoming << (2 * n)
            if key in rows:
                raise ValueError("duplicate observation word")
            rows[key] = (low, cell if fixed_cell is None else fixed_cell, word & 1)
    work["alternatives"] += len(rows)
    return rows


class Contract(NamedTuple):
    mask: int
    complete: bool
    verdicts: dict      # one entry per observed pattern, None per unresolved bit


def select(values, question):
    return tuple(v for j, v in enumerate(values) if question & (1 << j))


def compile_menu(rows, n, question, work, allowed=None):
    """Minimum nonadaptive distinguishing subset, or partial certificates."""
    full = (1 << (2 * n + 1)) - 1
    if allowed is None:
        allowed = full
    if (not rows or not 1 <= n <= g.BLOCK or type(allowed) is not int
            or not 0 <= allowed <= full or type(question) is not int or not 1 <= question <= 7):
        raise ValueError("bad probe contract")
    targets = {key: select(values, question) for key, values in rows.items()}
    conflicts = set()
    for a, b in combinations(targets, 2):
        work["pairs"] += 1
        if targets[a] != targets[b]:
            conflicts.add(a ^ b)
    work["differences"] += len(conflicts)
    complete = False
    for mask in sorted((m for m in range(full + 1) if m & ~allowed == 0),
                       key=lambda m: (m.bit_count(), m)):
        work["masks"] += 1
        for d in sorted(conflicts):
            work["hit_tests"] += 1
            if mask & d == 0:
                break
        else:
            complete = True
            break
    if not complete:
        mask = allowed
    groups = defaultdict(list)
    for word, values in targets.items():
        groups[word & mask].append(tuple(2 * x - 1 for x in values))
    policy = compass()
    verdicts = {}
    for key, group in groups.items():
        work["certificates"] += 1
        work["signed_entries"] += len(group) * question.bit_count()
        signed = policy.certificates(policy.np.array(group, dtype=policy.np.int8))
        verdicts[key] = tuple(None if x == 0 else int(x > 0) for x in signed)
    if complete != all(None not in v for v in verdicts.values()):
        raise ValueError("Compass disagrees with the pair test")
    return Contract(mask, complete, verdicts)


def read_probes(checker, mask, work):
    """Access the true row only after compilation. Preserve it for independent replay."""
    n = checker.horizon - checker.time
    if not 1 <= n <= g.BLOCK or not 0 <= mask < 1 << (2 * n + 1):
        raise ValueError("probe outside terminal block")
    work["probes"] += mask.bit_count()
    key = 0
    if mask >> (2 * n):
        key = g._read(checker.cells, 0) << (2 * n)
        work["probe_row_reads"] += 1
    bits = mask & ((1 << (2 * n)) - 1)
    limit = (bits.bit_length() + 1) // 2
    c, local = checker.control, {}
    for j in range(limit):
        read = 0
        for lane, addr in enumerate((c.x, checker.width + c.y)):
            if j == limit - 1 and not (bits >> (2 * j + lane)) & 1:
                continue
            if addr in local:
                value = local[addr]
                work["probe_local_reads"] += 1
            else:
                value = g._read(checker.cells, addr)
                work["probe_row_reads"] += 1
            read |= value << lane
        key |= (read << (2 * j)) & mask
        if j + 1 < limit:
            nxt, write = g._step(checker.program.code, checker.width, checker.time + j, c, read)
            local[c.x], local[checker.width + c.y] = write & 1, write >> 1
            c = nxt
            work["probe_steps"] += 1
            work["probe_local_writes"] += 2
    return key


def _direct(program, left, right, horizon, question, decode, fixed, work):
    w, cells, c = g._init(program, left, right, horizon)
    work["packing_reads"] += 2 * w
    for t in range(horizon):
        y = w + c.y
        read = g._read(cells, c.x) | (g._read(cells, y) << 1)
        work["packed_reads"] += 2
        work["direct_steps"] += 1
        if t + 1 == horizon:
            i = 8 * c.q + 2 * read
            q = program.code[i]
            if question & CELL and fixed is None:
                if c.x == 0:
                    fixed = program.code[i + 1] & 1
                else:
                    fixed = g._read(cells, 0)
                    work["packed_reads"] += 1
            return select((q & 1 if decode is None else decode[q], fixed), question)
        nxt, write = g._step(program.code, w, t, c, read)
        g._write(cells, c.x, write & 1)
        g._write(cells, y, write >> 1)
        work["packed_writes"] += 2
        c = nxt
    raise ValueError("empty suffix")


def observe(p, left, right, horizon, question, *, direct=False, reduce=True):
    """No history, advice, mutable input or external probe outcome accepted."""
    if type(question) is not int or not 1 <= question <= BOTH:
        raise ValueError("bad question")
    work = Counter()
    if horizon == 0:
        h.Law(p, left, right, horizon)
        work.update(validation_reads=2 * len(left), input_reads=int(bool(question & CELL)))
        return select((0, left[0] if question & CELL else None), question), work
    fixed = decode = None
    if reduce:
        pr = project(p, question, work)
        p, decode = pr.program, pr.decode
        work.update(projected_bytes=len(p.code), classes=len(decode), lanes=pr.lanes)
        if not pr.lanes:
            h.Law(p, left, right, horizon)
            work["validation_reads"] += 2 * len(left)
            q = 0
            if question & LOW and p.states > 1:
                for _ in range(horizon):
                    q = p.code[8 * q]
                work["control_steps"] += horizon
            work["input_reads"] += int(pr.frozen)
            return select((decode[q], left[0] if pr.frozen else None), question), work
        if pr.frozen:
            if type(left) is not bytes or not left:
                raise ValueError("bad left input")
            fixed = left[0]
            work["input_reads"] += 1
    if direct:
        return _direct(p, left, right, horizon, question, decode, fixed, work), work
    run = prefix(p, left, right, horizon)
    n = horizon - run.state.clock
    rows = alternatives(run.law, run.state, work, decode=decode, fixed_cell=fixed)
    plan = compile_menu(rows, n, question, work)
    key = read_probes(run.checker, plan.mask, work)
    work.update(run.law.work)
    work.update(run.checker.work)
    return plan.verdicts[key], work
