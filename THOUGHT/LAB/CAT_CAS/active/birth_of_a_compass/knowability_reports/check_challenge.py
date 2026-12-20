"""Independent all-permutation oracle and restored exchange replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_challenge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge successful beliefs before relying on them
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation model and exact audit bounds only
"""
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random
import json
import sys

from challenge import challenge, construct


def profiles(n, start=(1, 0)):
    if not n:
        yield ()
    for m in range(start[0], n+1):
        for t in range(m+1):
            if (m, t) >= start:
                for rest in profiles(n-m, (m, t)):
                    yield ((m, t),) + rest


def case(profile, rng):
    order = list(range(sum(m for m, _ in profile)))
    if rng:
        rng.shuffle(order)
    cells, goals, past = [], set(), []
    pos = 0
    for m, t in profile:
        goals.update(order[pos:pos+t])
        cells.append(order[pos:pos+m])
        if pos:
            past.append(order[:pos])
        pos += m
    return cells, goals, past


def costs(profile):
    d = [min(m-1, t) for m, t in profile]
    base = max((sum(d)+1)//2, (sum(d)+max(d)+2)//3)
    return base, base + int(len(profile)==1 and profile[0][1]==1 and profile[0][0]>=4)


def oracle(cells, goals):
    # Direct truth table over all compatible permutations, including cycles.
    n = sum(map(len, cells))
    pairs = list(combinations(range(n), 2))
    risk = set()
    wrong = bytearray()
    fails = {q: bytearray() for q in pairs}
    for rows in product(*(permutations(c) for c in cells)):
        p = dict(zip(sum(cells, []), sum(rows, ())))
        changed = {i for i in goals if p[i] != i}
        risk.update(changed)
        wrong.append(bool(changed))
        for a, b in pairs:
            fails[a, b].append({p[a], p[b]} != {a, b})
    return risk, len(wrong), int.from_bytes(wrong, 'little'), {
        q: int.from_bytes(v, 'little') for q, v in fails.items()}


def minimum(wrong, failures):
    # Exhaust every shorter list by breadth, merge duplicate commands.
    if not wrong:
        return 0
    masks = {v & wrong for v in failures if v & wrong}
    union = 0
    for v in masks:
        union |= v
    if union != wrong:
        return None
    def possible(start, depth, remaining):
        if not depth:
            return not remaining
        return any(possible(i+1, depth-1, remaining & ~items[i])
                   for i in range(start, len(items)-depth+1) if remaining & items[i])
    items = sorted(masks)
    for depth in range(1, len(items)+1):
        if possible(0, depth, wrong):
            return depth
    raise AssertionError


def verify(plan, fails, wrong, precise=False):
    alarm = 0
    for q in plan:
        alarm |= fails[tuple(sorted(q))]
    assert not wrong & ~alarm
    if precise:
        assert alarm == wrong
    return (alarm & ~wrong).bit_count()


def census():
    totals = Counter()
    rng = Random(188725)
    for n in range(3, 9):
        for profile in profiles(n):
            frozen, predicted = costs(profile)
            totals['profiles'] += 1
            for relabel in (False, True):
                cells, goals, past = case(profile, rng if relabel else None)
                labels = rng.sample(range(n), n) if relabel else range(n)
                risk, plan, precise = challenge(labels, past, goals)
                built = construct(n, past, goals)
                true_risk, count, wrong, fails = oracle(cells, goals)
                assert risk == true_risk, profile
                totals['worlds including relabel'] += count
                verify(built, fails, wrong)
                extra = verify(plan, fails, wrong)
                if precise is not None:
                    verify(precise, fails, wrong, True)
                if not relabel:
                    best = minimum(wrong, fails.values())
                    clean = minimum(wrong, [v for v in fails.values() if not v & ~wrong])
                    totals['original bound misses'] += frozen != best
                    totals['precise impossible'] += clean is None
                    totals['precise premium'] += clean is not None and clean > best
                    totals['collateral profiles'] += extra > 0
                    totals['no check necessary'] += not risk
                assert len(plan) == best == predicted == len(built), (profile, best, built)
                assert (None if precise is None else len(precise)) == clean, profile
                for i in range(len(plan)):
                    mask = 0
                    for q in plan[:i]+plan[i+1:]:
                        mask |= fails[q]
                    assert wrong & ~mask
                    totals['essential deletions including relabel'] += 1
    return dict(totals)


def scale():
    result = []
    for profile in (((4096,4096),), ((2,2),)*2048, ((3000,3000),(1096,500)),
                    ((4096,1),)):
        # Use disjoint successful sets here to avoid quadratic input volume.
        cells, goals, _ = case(profile, Random(887))
        history = cells if len(cells)>1 else []
        plan = construct(4096, history, goals)
        codes = [[] for _ in range(4096)]
        for j, test in enumerate(history+plan):
            for i in test:
                codes[i].append(j)
        counts = Counter(map(tuple,codes))
        assert all(counts[tuple(codes[i])] == 1 for i in goals)
        assert len(plan)==costs(profile)[1]
        result.append([len(profile),len(goals),len(plan)])
    return result


def replay():
    from joint import I, build, ring
    from check_joint import controls, obstruction
    from check_wall import machine, effect, transpose
    from transfer_wall import command, infer, lessons
    from wall import expand, relation

    totals = Counter()
    history = [(0,), (1,), (2,), (6,7)]
    targets = [(3,4,5), (3,4,5,6,7)]
    example = {}
    for tail in permutations(I[1:]):
        p = (0,)+tail
        b = ring(p)
        if build(b)[0] is not None or obstruction(controls(p)) != (4,336):
            continue
        totals['systems'] += 1
        ops = machine(controls(p),p)
        word, _ = expand(b)
        kit = {}
        for q in combinations(I,2):
            program = command(word,*q)
            outcome = effect(ops,program)
            assert outcome == transpose(*q)
            kit[q] = outcome, len(program)
            totals['setup commands verified'] += 1
            totals['setup symbols'] += len(program)
        law = {t[:3]:t[3] for t in relation(b)}
        old = lessons(b)
        assert len(old) == 336
        for h in old:
            guess = infer(law,dict(enumerate(h[:3])))
            # No actual row reaches the planner. The predicted output labels
            # only rename pairs, so the exact same question list is reusable.
            assert guess == h
            if not example:
                for goal in targets:
                    risk, weak, strong = challenge(guess, history, goal)
                    assert risk == set(goal)
                    assert len(strong) == len(weak) == 2
                    example[len(goal)] = strong
            totals['demonstrations'] += 1
            tests = {'three':example[3], 'five':example[5],
                     'repeat':[(6,7)]*2, 'anchor':[(0,i) for i in targets[1]]}
            compiled = {q:kit[tuple(sorted((guess[q[0]],guess[q[1]])))]
                        for group in tests.values() for q in group}
            for u,v in product(permutations(h[3:6]), permutations(h[6:])):
                row = h[:3]+u+v
                assert compiled[6,7][0] == transpose(*row[6:])
                totals['cases'] += 1
                wrong3 = u != h[3:6]
                wrong5 = row != h
                totals['wrong three'] += wrong3
                totals['wrong five'] += wrong5
                for name, plan in tests.items():
                    fired = False
                    for j,q in enumerate(plan):
                        out,cost = compiled[q]
                        totals[name+' replies'] += 1
                        totals[name+' symbols'] += cost
                        if out != transpose(row[q[0]],row[q[1]]):
                            fired = True
                            if j == 0:
                                totals[name+' first alarm'] += 1
                            break
                    totals[name+' alarms'] += fired
                    assert fired == {'three':wrong3,'five':wrong5,
                                     'repeat':False,'anchor':wrong5}[name]
    assert totals['systems']==160
    return dict(totals), example


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'], ['check']):
        raise SystemExit('Use record or check with assertions enabled')
    results = {'census':census(), 'scale':scale()}
    print(results, flush=True)
    results['replay'], results['plans'] = replay()
    text = json.dumps(results, indent=2, sort_keys=True)+'\n'
    path = Path(__file__).with_name('challenge_results.json')
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(text)
    assert path.read_text()==text
    print(results['replay'],results['plans'])
