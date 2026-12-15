"""Replay both fallback policies if the registered identity is falsified.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
import sys
import inspect
from types import FunctionType
from source61 import HERE,PARENT,pin,require,fetch,seal
import run61 as trial
import meter60
import meter61


def bind():
    require(pin(HERE/"meter61.py")=="dfed826c8fdfbcad9b17c4b8c02e9c1096f9cc22fdf75a40b19d037bd2a7f2cd"
            and pin(HERE/"run61.py")=="44594d3c97d79d939f2d80bcca3c9757cf882ffb394af352b8943728f191e914"
            and pin(PARENT/"meter60.py")=="75bee6fb5a6261d7dd31d1eda242550ddde5b888173a6521c1cdf6ab75de67f0",
            "changed meter")


def compare_to_own_policy(config):
    registered = meter61.meter(config)
    def apply(fn,args,methods):
        # Access the same pre-assertion table using the frozen meter
        # and exactly its original closures, costs and trace replay.
        values = inspect.getclosurevars(fn).nonlocals
        return values["env"]["compare"](*args,values["prior_config"],methods)
    old = meter60.meter(config[1:])
    def compare(*args):
        try:
            item = registered(*args)
            rejected = False
        except ValueError as err:
            if str(err)!="inherited opening":
                raise
            item = apply(registered,args,tuple(meter61.CAPS))
            rejected = True
        rows,hints = item["rows"],item["notes"]
        def same(arm,sample,label):
            return (rows[arm][:2]==sample["rows"][label][:2] and
                    hints[arm]["trace"]==sample["notes"][label]["trace"])
        require(same("active",item,"analytic"),"algebraic rival")
        fallback = "experiment" not in hints["active"]
        require(rejected==(fallback and not same("active",item,"rollback")),"unreproduced mismatch")
        if fallback:
            reference = apply(old,args,("direct","active"))
            require(same("active",reference,"direct") and same("rollback",reference,"active"),
                    "fallback vs direct and full")
        if rejected:
            events = [row for row in hints["rollback"].get("contests",[]) if row[3]==2]
            require(events,"no branching witness")
            print("different policies",rows["active"][1],rows["rollback"][1],
                  hints["active"]["trace"][:16],hints["rollback"]["trace"][:16],events[:2],flush=True)
        return item
    return compare


def part(i,mode):
    bind()
    fn = trial.predict
    checked = FunctionType(fn.__code__,dict(fn.__globals__,meter=compare_to_own_policy))
    checked(i,mode)


def evidence(mode):
    bind()
    archive,tags = trial.restore()
    failures = []
    total = 0
    for i,bag in enumerate(archive):
        for name,item in bag.items():
            notes = item["notes"]
            rows = item["rows"]
            if "experiment" in notes["active"]:
                continue
            total += 1
            a,r = notes["active"],notes["rollback"]
            if rows["active"][:2]!=rows["rollback"][:2] or a["trace"]!=r["trace"]:
                failures.append([i,name,rows["active"],rows["rollback"],a["trace"],r["trace"],
                                 [row for row in r.get("contests",[]) if row[3]==2]])
    require(failures and all(r[-1] for r in failures),"original rejection lost")
    print("fallback failures",total,len(failures),[(r[0],r[1]) for r in failures],flush=True)
    seal("fallback61",dict(original_identity=False,code=pin(HERE/"ledger61.py"),
                   sources=tags,comparisons=total,failures=failures),mode)


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        trial.call("writer61.py","check")
        trial.call("transfer61.py","check")
        def call(name,kind,i,mode):
            require(name=="run61.py" and kind=="part","unexpected trial")
            trial.call("ledger61.py","part",i,mode)
        batch = FunctionType(trial.batch.__code__,dict(trial.batch.__globals__,call=call))
        batch("check")
        trial.call("ledger61.py","evidence","check")
        trial.call("run61.py","grade","check")
    elif sys.argv[1]=="part":
        part(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=="evidence":
        evidence(sys.argv[2])
    else:
        raise SystemExit("ledger61.py check | part INDEX MODE | evidence MODE")
