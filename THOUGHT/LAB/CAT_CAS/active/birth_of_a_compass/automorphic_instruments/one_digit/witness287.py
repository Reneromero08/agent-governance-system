"""Derive a compulsory measurement set from certificates of necessity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh witness287.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose the next single-source falsification measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from pathlib import Path
import json

from design282 import check


def forced_menu(success_sets):
    """Return a unique least menu when singleton constraints already suffice.

    Each key identifies one obligation. Each value gives all actions that can
    meet it. Empty values remain explicit failures. No action probabilities,
    domain labels or enumeration of subsets are needed.
    """
    forced, impossible = {}, []
    for case,actions in success_sets.items():
        if not actions:
            impossible.append(case)
        elif len(actions)==1:
            forced.setdefault(next(iter(actions)),case)
    uncovered = [key for key,actions in success_sets.items()
                 if actions and set(actions).isdisjoint(forced)]
    return forced, impossible, uncovered


def run():
    # Guard against the false inference that a forced set always covers.
    check(forced_menu({0:{1},1:{2,3},2:set()})==({1:0},[2],[1]),"missing constraint")
    data = json.loads(Path("events287.json").read_bytes())
    routes = json.loads(Path("sealed287.json").read_bytes())
    check(len(data["events"])==len(routes["rows"])==684,"coverage")
    for i,key in enumerate(sorted(data["panels"])):
        cases = data["events"][342*i:342*(i+1)]
        wins = {}
        for r in cases:
            name = tuple(r["pair"])
            k = r["choice"]
            check(name not in wins and k not in r["substitutes"],"event binding")
            wins[name] = set(r["substitutes"]) | ({k} if r["excludes"] else set())
            check(wins[name]==set(r["winners"]),"substitute semantics")
        forced,missing,rest = forced_menu(wins)
        check(not rest and data["panels"][key]["menu"]==[sorted(forced)],"minimum menu")
        print(key, sorted(forced.items()),"unresolved",len(missing))

    # Same mean, same precision, different unique test each time. Exact local
    # moment model, 99:1 mixture of -v and 99v. Not an automorphic existence claim.
    worlds = {}
    for axis in range(3):
        v = [int(i==axis) for i in range(3)]
        means = tuple(99*(-x)+99*x for x in v)
        check(means==(0,0,0),"visible")
        worlds[axis] = {i for i,x in enumerate(v) if 99*x*x+(99*x)**2>0}
        check(all(v[i]*v[j]==0 for i in range(3) for j in range(i)),"off diagonal")
    check(forced_menu(worlds)==({0:0,1:1,2:2},[],[]),"three forced diagonals")
    print("Identical context with three disjoint winners in local moment model")


if __name__=="__main__":
    run()
