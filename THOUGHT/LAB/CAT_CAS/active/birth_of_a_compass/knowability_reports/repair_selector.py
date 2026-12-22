"""Choose backups using only aligned whole-program success bits.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_repair_team.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn directed rescue from prior execution failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import combinations
from random import Random

TEAMS = [(*t,41) for t in combinations(range(41),3)]


def masks(rows):
    return [sum(1<<i for i,hits in enumerate(rows) if a in hits) for a in range(42)]


def choose(rescues):
    def quality(t):
        a,b,c = (rescues[i] for i in t[:3])
        unique = min((a & ~(b|c)).bit_count(), (b & ~(a|c)).bit_count(), (c & ~(a|b)).bit_count())
        return (a|b|c).bit_count(),unique,a.bit_count()+b.bit_count()+c.bit_count()
    return list(max(TEAMS,key=quality))


def learn(rows):
    assert len(rows)==64
    wins = masks(rows)
    edges = [[b & ~a for b in wins] for a in wins]
    repairs = edges[41]
    live = choose(repairs)
    reverse = masks(rows[::-1])
    assert live==choose([b & ~reverse[41] for b in reverse])
    def top(values):
        return sorted(sorted(range(41),key=lambda i:-values[i].bit_count())[:3])+[41]
    greedy = []
    covered = 0
    for _ in range(3):
        pick = max((i for i in range(41) if i not in greedy),
                   key=lambda i:(repairs[i]&~covered).bit_count())
        greedy.append(pick)
        covered |= repairs[pick]
    ids = dict(live=live,greedy=sorted(greedy)+[41],strength=top(wins),single=top(repairs),
               primary=[41])
    rng = Random(100039)
    shams = []
    for _ in range(199):
        null = []
        for i in range(41):
            bits = []
            for start in (0,32):
                flags = [i in row for row in rows[start:start+32]]
                rng.shuffle(flags)
                bits.extend(flags)
            col = sum(1<<j for j,ok in enumerate(bits) if ok)
            assert col.bit_count()==wins[i].bit_count()
            null.append(col & ~wins[41])
        shams.append(choose(null))
    return dict(ids=ids,shams=shams,edges=edges)


def pick(ops,members):
    if ops[41]['code']:
        return 41
    eligible = [(ops[i]['code'].count('-'),ops[i]['code'],i) for i in members if ops[i]['code']]
    return min(eligible)[2] if eligible else 255


def route(ops):
    return bytes(pick(ops,t) for t in TEAMS).hex()
