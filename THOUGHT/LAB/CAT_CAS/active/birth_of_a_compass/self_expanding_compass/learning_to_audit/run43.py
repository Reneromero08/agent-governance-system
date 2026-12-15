"""Seal the development procedure, restart to discover, restart again to score.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
import json
import subprocess
import sys

from books43 import HERE, require, pin, hindsight, PIN30, PIN31, P42

STEPS = ("development","discovery","transfer")
PACKETS = ("reader43.holo","clocks43.holo","transfer43.holo")


def sources():
    names = ("Clock.lean","protocol.md","bank43.py","books43.py","clean43.py","phase43.py",
             "practice43.py","proof43.py","worlds43.py","evaluate43.py","witness43.py",
             "verdict43.py","run43.py")
    return {name:pin(HERE/name) for name in names}


def stage(step,mode):
    from bank43 import save,recover,ancestor,fetch,seal
    from practice43 import train
    from evaluate43 import discover,grade
    from proof43 import proof
    from witness43 import exhaustive
    if step=="development":
        policy,params = ancestor()
        program,log = train()
        record = save(program,policy,params)
        payload = dict(writer=record,proof=proof(),practice=log,exhaustive=exhaustive(),
                       historical=hindsight(),baseline=[PIN30,PIN31,P42],inputs=sources())
        print("learned",program,log["stats"],"ranks",record["ranks"],flush=True)
    else:
        source = get_pin("development")
        root = fetch(PACKETS[0],source)
        require(sources()==root["inputs"],"changed frozen source")
        # This is the only path from fitted instructions into deployment.
        censor,inst = recover(root["writer"],*ancestor())
        if step=="discovery":
            archive = discover(censor,inst,tuple(root["practice"]["empirical"]))
            payload = dict(reader=source,archive=archive)
        else:
            trial = get_pin("discovery")
            cold = fetch(PACKETS[1],trial)
            require(cold["reader"]==source,"wrong reader")
            results = grade(cold["archive"])
            from verdict43 import verdict
            report = verdict(cold["archive"],results)
            print(report,flush=True)
            payload = dict(reader=source,trial=trial,verdict=report,**results)
            print(results["costs"]["primary"],results["comparisons"],flush=True)
            print({k:v for k,v in results["follow"].items() if k.startswith("primary/")},flush=True)
    digest = seal(PACKETS[STEPS.index(step)],mode,payload)
    filepath = HERE/(step+".sha256")
    if mode=="record" and not filepath.exists():
        with filepath.open("x") as f:
            f.write(digest+"\n")
    require(digest==get_pin(step),"digest "+step)


def get_pin(step):
    result = (HERE/(step+".sha256")).read_text().strip()
    require(len(result)==64 and pin(HERE/PACKETS[STEPS.index(step)])==result,"pin "+step)
    return result


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for step in STEPS:
            subprocess.run([sys.executable,"-B",str(HERE/"run43.py"),step,"check"],check=True)
        print("Reader 43 replayed byte for byte across three processes")
    elif sys.argv[1:] and sys.argv[1] in STEPS and sys.argv[2:] in (["check"],["record"]):
        stage(*sys.argv[1:])
    else:
        raise SystemExit("run43.py check, or <development|discovery|transfer> <record|check>")
