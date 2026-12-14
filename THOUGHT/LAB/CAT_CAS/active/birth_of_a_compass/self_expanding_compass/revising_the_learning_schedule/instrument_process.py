"""Keep problems and clocks in the instrument process. Hash every commitment and its paid answer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how much to spend building a model and when to trust it from one-bit observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with supplied duration and prediction operators
"""
from hashlib import sha256
import json
import subprocess
import sys

from records import ROOT,LIMIT,check
from changing_sources import generate,tasks


def run(kind,args,stages):
    stamps,ledger = [],[]
    worlds = {}
    for stage in dict.fromkeys(stages):
        worlds[stage] = [generate(*task) for task in tasks(stage)]
    proc = subprocess.Popen([sys.executable,"-B","-s",str(ROOT/"reader_process.py"),kind,json.dumps(args)],
                            cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    rx,tx = proc.stdout,proc.stdin
    try:
        for stage in stages:
            width = int.from_bytes(rx.read(1))
            check(width<=9 and (width or len(ledger)==1),"Missing commitments")
            bills = []
            for i,world in enumerate(worlds[stage] if width else []):
                log = sha256()
                for row in world["rows"]:
                    orders = rx.read(width)
                    check(len(orders)==width and max(orders)<65,"Invalid purchase")
                    bits = bytes(row>>a&1 for a in orders)
                    tx.write(bits)
                    tx.flush()
                    log.update(orders+bits)
                bills.append(dict(case=world["stamp"],transcript=log.hexdigest(),width=width,
                                  charged=LIMIT*width,visits=LIMIT*width*world["cost"]))
                if (i+1)%8==0:
                    print(stage,width,i+1,flush=True)
            ledger.append(bills)
        body = json.loads(rx.read())
    finally:
        tx.close()
        rx.close()
        status = proc.wait()
    check(status==0,"Reader failed")
    return dict(data=body,bills=ledger)
