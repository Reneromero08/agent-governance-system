"""Synthesize paired measurements from source data, then close an action model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_interference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-calibrated interference and transfer across invisible transitions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from itertools import product
from sympy import QQ_I
from echo import apply, dot, flip, Stop

Z, O, I = QQ_I.zero, QQ_I.one, QQ_I(0, 1)
PAIRS = tuple(product(range(3), repeat=2))


def unit(n, k):
    return [O if i == k else Z for i in range(n)]


def rows(settings):
    # If the odd coefficient is unknown, cancel its formal contribution.
    offset, a, b, r, t = settings
    for j, k in PAIRS:
        x = [offset, Z, Z, Z, Z]
        if j:
            x[j] += a
        if k:
            x[k] += b
        if j and k:
            if j == k:
                x[j] += r
            else:
                x[3] = r
                x[4] = (t if t is not None else O) * QQ_I(k-j)
        yield x


def reduce_row(v, weights, basis, stats):
    for i, (u, w) in basis.items():
        if v[i]:
            stats['eliminations'] += 1
            weights = [a-v[i]*b for a, b in zip(weights, w)]
            v = [a-v[i]*b for a, b in zip(v, u)]
    return v, weights


def compile_meter(settings, complex_field, stats):
    basis = {}
    for j, row in enumerate(rows(settings)):
        stats['templates'] += 1
        v, weights = reduce_row(row, unit(len(PAIRS), j), basis, stats)
        k = next((i for i, x in enumerate(v) if x), None)
        if k is not None:
            basis[k] = ([x/v[k] for x in v], [x/v[k] for x in weights])
    target = [Z, Z, Z, O, I if complex_field else Z]
    rem, w = reduce_row(target, [Z]*len(PAIRS), basis, stats)
    return None if any(rem) else [-x for x in w]


def learn(read, measure, name, memory, orient=True, deny=lambda p: False):
    cache, log, witness = {}, [], None
    stats = dict(ops=0, templates=0, eliminations=0, terms=0, installs=0,
                 calibrations=0, denied=0, products=0, discarded=0)
    rig = memory.setdefault(name, {})
    prep, edges, inv, mixture = [], {}, [], None
    field = 'complex' if rig.get('complex') else 'real'

    def ask(*words):
        if words not in cache:
            lengths = [len(p) if p not in (None, '?') else 0 for p in words]
            cost = 2*sum(lengths)
            if len(cache) >= 25000 or max(lengths) > 128 or stats['ops']+cost > 2000000:
                raise Stop('cap')
            cache[words] = (read if len(words) == 1 else measure)(*words)
            stats['ops'] += cost
        return cache[words]

    def product_of(x, y):
        args = (None, x, y)
        stats['products'] += 1
        result = Z
        for (j, k), coeff in zip(PAIRS, rig[field]):
            if coeff:
                stats['terms'] += 1
                result += coeff*ask(args[j], args[k])
        return result

    try:
        if ask('') != O:
            raise Stop('source')
        if 'settings' not in rig:
            c = ask(None, None)
            a, b = ask('', None)-c, ask(None, '')-c
            rig['settings'] = (c, a, b, ask('', '')-c-a-b, None)
            stats['calibrations'] += 1
        if 'real' not in rig:
            rig['real'] = compile_meter(rig['settings'], False, stats)
            if rig['settings'][4] is not None:
                rig['complex'] = compile_meter(rig['settings'], True, stats)
                if rig['complex']:
                    field = 'complex'
        if not rig['real']:
            raise Stop('no metric')
        while True:
            prep, inv, edges, log = [''], [[O]], {}, []
            restart = False
            for j, base in enumerate(prep):
                for action in '0123':
                    p = base+action
                    h = ask(p)
                    if orient and rig['settings'][4] is None and h.y:
                        c, a, b, r, _ = rig['settings']
                        length = product_of(p, p)
                        d = ask('', p)
                        t = (d-c-a-b*length-r*QQ_I(h.x))/QQ_I(h.y)
                        rig['settings'] = (c, a, b, r, t)
                        rig['complex'] = compile_meter(rig['settings'], True, stats)
                        witness = dict(word=p, h=str(h), square=str(length), raw=str(d),
                                       odd=str(t), prior=list(prep), reads=len(cache))
                        if rig['complex']:
                            field, restart = 'complex', True
                            stats['discarded'] += len(log)
                            break
                    column = [product_of(q, p) for q in prep]
                    coords = apply(inv, column)
                    delta = product_of(p, p)-dot([flip(x) for x in column], coords)
                    assert not delta.y and delta.x >= 0
                    if not delta:
                        edges[j, action] = coords
                        continue
                    if deny(p):
                        stats['denied'] += 1
                        continue
                    v = [flip(x)/delta for x in coords]
                    inv = [[t+x*y for t, y in zip(row, v)]+[-x/delta]
                           for row, x in zip(inv, coords)]+[[-y for y in v]+[O/delta]]
                    log.append(dict(parent=j, p=p, c=coords, delta=delta,
                                    reads=len(cache), ops=stats['ops']))
                    edges[j, action] = unit(len(prep)+1, len(prep))
                    prep.append(p)
                    stats['installs'] += 1
                if restart:
                    break
            if not restart:
                break
        if len(edges) != 4*len(prep):
            raise Stop('open')
        for col in edges.values():
            col.extend([Z]*(len(prep)-len(col)))
        if field == 'complex':
            mixture = apply(inv, [product_of(p, '?') for p in prep])
        status = 'certified'
    except Stop as exc:
        status = str(exc)
    return dict(status=status, field=field, prep=prep, edges=edges, inverse=inv,
                cache=cache, stats=stats, log=log, witness=witness, mixture=mixture)
