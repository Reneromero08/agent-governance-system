"""Replay sealed student decisions in a fresh child, with no channel to the grader.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from pathlib import Path
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent


class Lab:
    def __init__(self,reflection):
        self.task = subprocess.Popen([sys.executable,"-IB",str(HERE/"student69.py")],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.send(json.dumps(reflection))
        assert self.read()==dict(counts=[[144,16],[3872,64],[144,96]])

    def send(self,x):
        print(x,file=self.task.stdin,flush=True)

    def read(self):
        line = self.task.stdout.readline()
        if not line:
            raise RuntimeError("lost dialogue")
        return json.loads(line)

    def __enter__(self):
        return self

    def __exit__(self,exc_type,*_):
        if not exc_type:
            self.send("stop")
        self.task.stdin.close()
        result = self.task.wait()
        if not exc_type and result!=0:
            raise RuntimeError("student failure")

    def trial(self,panel,physical,arm,memory,budget):
        self.send("begin")
        assert self.read()==dict(ready=1)
        self.send(json.dumps(dict(task=panel,arm=arm,memory=memory,budget=budget)))
        log = []
        seen = set()
        while True:
            r = self.read()
            if set(r)=={"done"}:
                out = r["done"]
                assert log==[step[:2] for step in out.get("trial",{}).get("trace",[])]
                return out
            if set(r)!={"ask"}:
                raise ValueError("unexpected request")
            j = r["ask"]
            if type(j)!=int or not 0<=j<len(physical) or j in seen or len(log)>=budget:
                raise ValueError("illegal query")
            seen.add(j)
            log.append([j,physical[j]])
            self.send(physical[j])
