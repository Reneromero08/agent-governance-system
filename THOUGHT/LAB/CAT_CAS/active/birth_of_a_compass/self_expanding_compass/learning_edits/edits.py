"""Represent an unresolved relation and the local effect of a proposed table update.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import numpy as np

from anchor import check, ident

LENGTH = 9*8*2


def quality(raw):
    # Encode three integer coordinates without aliasing. The largest
    # coordinate has absolute value at most 1024.
    packed = np.abs(raw[0]+2049*raw[1].astype(np.int64)+2049**2*raw[2].astype(np.int64))
    unique, size = np.unique(packed, return_counts=True)
    zero = int(size[0]) if unique[0] == 0 else 0
    # For m nonzero antipodal pairs with the same absolute key there
    # are m*(m-1) tied signed pairs. At zero include the flat reading.
    tied = int(size @ (size-1))+zero*(zero+2)
    return [len(unique)-int(zero > 0), -tied]


def buckets(raw):
    # Distinct signed hypotheses including the flat control. If two
    # other readings already differ, one table edit cannot merge them.
    v = np.column_stack((raw, -raw, np.zeros(3, dtype=np.int32)))
    out = []
    for j in range(3):
        names = v[(j+1)%3]*2049+v[(j+2)%3]
        order = names.argsort(kind="stable")
        keys = names[order]
        for gap in range(1, len(keys)):
            same, = np.nonzero(keys[:-gap] == keys[gap:])
            if not len(same):
                break
            p, q = order[same], order[same+gap]
            old = v[j, p]-v[j, q]
            hit = np.abs(old) <= 16
            if np.any(hit):
                out.append((j, p[hit], q[hit], old[hit]))
    return out


def statistics(groups, signed, tables, options):
    # No target labels here. Provide the number of witnesses in each
    # class of old distance, move size and relative direction.
    count = np.zeros((len(options), LENGTH), np.int32)
    work = 0
    for a, p, q, old in groups:
        indices, = np.nonzero(options//256 == a)
        if not len(indices):
            continue
        locations = options[indices] % 256
        diff = signed[np.ix_(p, locations)]-signed[np.ix_(q, locations)]
        effect = -2*tables[a, locations]*diff
        work += effect.size
        where, which = np.nonzero(effect)
        delta = effect[where, which]
        earlier = old[where]
        check(not np.any(earlier % 2), "Nonintegral class")
        slots = (np.abs(earlier)//2*8+np.abs(delta)//2-1)*2+(earlier*delta < 0)
        np.add.at(count, (indices[which], slots), 1)
    return count, work


def coupling(law, tables):
    # Try each unused reference pulse against the measured ambiguity.
    # Each uncoupled observation is constant, so it is centered at zero.
    responses = tables @ law.T
    active = np.zeros_like(responses)
    path = []
    while len(path) < 3:
        proposals = []
        for a in range(3):
            if any(row[0] == a for row in path):
                continue
            next_view = active.copy()
            next_view[a] = responses[a]
            proposals.append((quality(next_view), -a))
        best, selected = max(proposals)
        check(best >= quality(active), "Refinement violated")
        active[-selected] = responses[-selected]
        path.append([-selected, best])
    return active, path


def walk(case, votes, observations=None, exact=False, options=None):
    law, tables = case.law, case.start.copy()
    # The old pair readings are constant. The controller adds a reference
    # pulse only on that collision. Its propagated responses are in half
    # sums, with the actual meter returning two times these values.
    off = 8*tables.sum(axis=1)
    check(len(law) and off.shape == (3,), "Missing old prediction")
    signed = np.vstack((law, -law, np.zeros((1, 256), dtype=np.int32)))
    raw, pulses = coupling(law, tables)
    start = best = quality(raw)
    edits, terms, tested = [], 0, 1
    for choices, coin in zip(case.moves if options is None else options, case.ties, strict=True):
        if best == [len(law), 0]:
            break
        group = buckets(raw)
        phi, work = statistics(group, signed, tables, choices)
        terms += work
        values = phi @ votes
        def evaluate(k):
            a, b = divmod(int(choices[k]), 256)
            trial = raw.copy()
            trial[a] -= 2*tables[a, b]*law[:, b]
            return quality(trial), trial
        if exact:
            pool = [evaluate(k) for k in range(len(choices))]
            at = max(range(len(pool)), key=lambda k: pool[k][0])
            score, updated = pool[at]
            tested += len(pool)
        else:
            at = int(values.argmax())
            score, updated = evaluate(at)
            tested += 1
        ix = int(choices[at])
        accepted = score > best or (score == best and bool(coin))
        if observations is not None:
            observations.append((phi[at].copy(), score[1]-best[1]))
        edits.append([ix, score, accepted, int(values[at]), int(work)])
        if accepted:
            best, raw = score, updated
            a, b = divmod(ix, 256)
            tables[a, b] *= -1
    check((tables @ law.T == raw).all(), "Edit accounting drift")
    rec = dict(start=start, final=best, success=best == [len(law), 0], actions=edits,
               coupling=pulses, gate_candidates=6,
               trials=tested, terms=int(terms), baseline=off.tolist(), remaining=ident(raw.tolist()))
    return rec, tables


def fitness(logs):
    return [sum(t["success"] for t in logs), -sum(len(t["actions"]) for t in logs),
            sum(t["final"][1] for t in logs)]
