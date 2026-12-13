"""Choose fixed menus and packet-specific pairs from sealed wave and product predictions only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh menu210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from math import sqrt

from band210 import FROZEN, check, committed, finish, options, pins, require
from batch210 import SECONDARY
from choose210 import LENGTHS

SITES = tuple(range(7))
CUTOFF = Q(1, 10**10)
SRC = ("MENU210.md", "menu210.py", "choices.json", "choose210.py", "batch210.py")


def scores(table, menu):
    # For one packet compute the value of choosing one site before
    # the length, and that of buying all sites and then taking a witness.
    j = max(menu, key=lambda h: min(table[h]))
    a = min(table[j])
    b = min(max(table[h][k] for h in menu) for k in range(4))
    require(0 <= a <= b, "Inverted decision order")
    return j, a, b


def matrix(row):
    d = [list(map(Q, v)) for v in row["squared"]]
    require(len(d) == 7 and all(len(r) == 4 for r in d) and
            list(map(min, d)) == list(map(Q, row["worst"])) and
            scores(d, SITES)[0] == row["maximin"], "Forecast mismatch")
    return d


def menus(tables):
    values = {}
    for n in range(1, 8):
        for menu in combinations(SITES, n):
            rows = [scores(d, menu) for d in tables]
            values[menu] = tuple(min(row[h] for row in rows) for h in (1, 2))
    return values


def select(tables):
    bank = menus(tables)
    winners = {}
    for n in range(1, 8):
        subset = [m for m in bank if len(m) == n]
        winners[str(n)] = {}
        for j, name in enumerate(("single", "all")):
            pick = max(subset, key=lambda m: bank[m][j])
            winners[str(n)][name] = dict(menu=list(pick), value=str(bank[pick][j]),
                                         selection=[scores(d, pick)[0] for d in tables] if not j else None)
    per_packet = []
    for d in tables:
        pair = max(combinations(SITES, 2), key=lambda m: scores(d, m)[2])
        per_packet.append(dict(menu=list(pair), value=str(scores(d, pair)[2])))
    return winners, per_packet


def run(write):
    committed(*FROZEN)
    src = pins(*SRC)
    data = check("choices.json")
    require(tuple(data["secondary_packets"]) == SECONDARY and tuple(data["lengths"]) == LENGTHS,
            "Population or prefix order")
    tables = [matrix(r) for r in data["rows"]]
    winners, per_packet = select(tables)
    for n, v in winners.items():
        print(n, [(tag, p["menu"], round(sqrt(Q(p["value"])/CUTOFF), 6)) for tag, p in v.items()])
    print("Worst individual pair", min(sqrt(Q(p["value"])/CUTOFF) for p in per_packet))
    finish("menu.json", src, write, winners=winners, personal=per_packet, secondary_packets=SECONDARY,
           scope="Post-prediction designs frozen before generating any gas references.")


if __name__ == "__main__":
    run(options(__doc__).write)
