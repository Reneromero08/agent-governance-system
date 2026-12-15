"""Post-hoc component checks on the longest original development prefixes only.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
from collections import Counter
from evidence44 import historical, halves, pick, PREFIX, FUTURE, require, masked_replay
from run44 import fetch
from trial44 import versions, cohorts, complete
from scale44 import extend, symbols, MULTIPLES, observations
from grade44 import checked
from induct44 import decode, propose, transform
from repeat44 import audit, BEGIN
from phase43 import Phase
from evidence44 import checksum


def remove():
    source, _ = fetch("search44")
    sweep, _ = fetch("scale44")
    inherited = (16,96,56,1)
    program, gate = decode(source["fit"]["code"],inherited)
    code, rule, *_ = historical()
    size = max(MULTIPLES)*PREFIX
    counts = Counter()
    for i,seed in dict(cohorts())["development"]:
        base = halves(seed,size,code,rule)
        suffix = halves(seed+2,FUTURE,code,rule)
        for name,sides,_,_ in extend(seed,size+FUTURE):
            if name=="fair":
                continue
            _,book = pick(base,sides[:size])
            _,trail,parent = masked_replay(book,inherited)
            require(not complete(parent.export()), "unexpected parent")
            stream = symbols(trail[:-1])
            jobs, future = pick(suffix,sides[size:])
            for key,edit in versions(program,inherited):
                outcome = propose(stream, edit, gate, inherited)
                if key=="child":
                    audit(stream, edit, inherited, gate, outcome)
                result = checked(outcome["program"] or parent.export(), sides[size:],
                                 jobs,future,code,rule)
                counts[key] += result["verified"]
    require(counts["child"] == sweep["counts"][str(max(MULTIPLES))]["child"],"sweep mismatch")
    return counts


def residuals():
    """Grade-only check of raw slot coverage versus the actual final table."""
    source, _ = fetch("search44")
    answers, ref = fetch("predict44")
    report, _ = fetch("repeat44")
    require(report["predictions"] == ref, "different repeat")
    inherited = (16,96,56,1)
    program, gate = decode(source["fit"]["code"],inherited)
    code, rule, *_ = historical()
    size = 16*PREFIX
    for i,row in enumerate(report["rows"]["16"]):
        if row["child"] == 3:
            continue
        seed = BEGIN + 10*i
        base = halves(seed,size,code,rule)
        for name,sides,d,start in extend(seed,size+FUTURE):
            target = answers["archive"][i]["16"+name]
            if name == "fair" or target["tables"]["child"][0]:
                continue
            _,book = pick(base,sides[:size])
            _,trail,_ = masked_replay(book,inherited)
            require(checksum(trail) == target["trace"], "unrecognized trace")
            stream = symbols(trail[:-1])
            counts = observations(stream,program[1:],sides,d,start)
            clock = Phase((program[0],*inherited[1:]))
            for event in stream:
                clock.feed(transform(event,program[1:]))
            print(i, name, d, dict(counts), clock.events[-2:],
                  "blanks",clock.cycle.count(0) if clock.cycle else "no table")


if __name__ == "__main__":
    print(dict(remove()))
    residuals()
