"""Separate per-episode observations from information already in development receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from bound_value import (BASE,LEARNING,TESTING,VERDICT,counts,decisions,installation,
                         json,old_expressions,read,require,sys)
from ceiling import analyze


def revise(alive,predictions,won):
    if any(won):
        for s,choices in zip(alive,predictions,strict=True):
            s.intersection_update({i for i,b in choices.items() if won[int(b)]})


def diagnose():
    packet = read("learning.holo",LEARNING)
    truth = read("assessment.json",VERDICT)
    old,extra = old_expressions(packet),packet["expressions"]
    def start():
        return [set(old),set(range(len(extra)))]
    live = start()
    trace = []
    for row in packet["development"]:
        for t,block in enumerate(row["purchases"]):
            for k,r in enumerate(block):
                w = installation(row["seed"]+8*t+k,row["n"])
                _,won,_ = analyze(w)(range(len(w.decks)))
                require(won==r["won"])
                revise(live,decisions(counts(w),old,extra),won)
        trace.append([sorted(s) for s in live])
    require(not live[0] and live[1])
    trapped = []
    replay = [0,0,0]
    for i,r in enumerate(read("testing.holo",TESTING)["rows"]):
        n,seed = r["n"],r["seed"]
        original = truth["groups"][i//64][i%64]
        if not r["steps"][-1]["after"]["learned"]["active"]:
            possible = start()
            for j in range(24):
                w = installation(seed+j,n)
                _,won,_ = analyze(w)(range(len(w.decks)))
                revise(possible,decisions(counts(w),old,extra),won)
            trapped.append(dict(index=i,survivors=sorted(possible[0]),
                                failed=original["tallies"]["learned"][1]))
        for j,style in enumerate(("context","row","mixed","paired")):
            w = installation(seed+40+j,n,style,4)
            _,new = decisions(counts(w),old,extra)
            votes = {int(new[k]) for k in live[1]}
            if len(votes)!=1:
                replay[2] += 1
            else:
                replay[1-original["releases"][j]["won"][next(iter(votes))]] += 1
    print("Training",trace[0],trace[-1],"trapped",trapped,"retrospective",replay)
    return dict(source=[LEARNING,TESTING,VERDICT],training=trace,trapped=trapped,
                retrospective=replay)


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]))
    raw = json.dumps(diagnose(),sort_keys=True,indent=2)+"\n"
    path = BASE/"reset.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("x") as stream:
            stream.write(raw)
    require(path.read_text()==raw)
