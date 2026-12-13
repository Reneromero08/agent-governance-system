"""Verify sealed message-only deployment with the original phase rig and an independent clock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import subprocess
import sys

from transfer_base import (ARMS,CAPS,FILES,HERE,KIND,LAB,OUTSIDE,PIN,bind,check,cli,decode,
                           digest,hashes,ident,open_record,pack,policy_bank,proof,save,tasks,wrap)
from encode_sender import exercise

REFERENCE = "211c9c712b70bf3f66f19e1b5fc2cec5de4641860c7c1adc28aa394dc999cb75"


def clock_rows(lag):
    # Direct integer summation, independent of the supplied numpy correlations.
    rows = []
    for x in product((-1,0,1), repeat=11):
        if x.count(1)!=3 or x.count(-1)!=3:
            continue
        c = tuple(sum(a*x[(i+k)%11] for i,a in enumerate(x)) for k in range(6))
        d = sum(a*a*(x[(i+1)%11]*x[(i+3)%11]+x[i-1]*x[i-3]) for i,a in enumerate(x))
        rows.append(((d,c[lag]) if lag else (d,),c,d))
    check(len(rows)==9240 and len(set(rows))==230, "Incomplete clock")
    return rows


class Runtime:
    def __init__(self, program, depth, symbols, seed):
        self.tree = program["sender"]
        self.decoding = program["receiver"]
        check(len(self.decoding)<=symbols, "Message alphabet exceeded")
        self.cap, self.seed = depth, seed
        self.n = self.reads = self.worst = 0
        self.trace = sha256()

    def send(self, read):
        node = self.tree
        count = 0
        while isinstance(node,list):
            j, branches = node
            check(type(j) is int and j>=0, "Invalid question")
            count += 1
            check(count<=self.cap, "Excessive reads")
            answer = read(j)
            node = branches[pack(answer).decode("ascii")]
        check(type(node) is int and 0<=node<len(self.decoding), "Illegal message")
        self.reads += count
        self.worst = max(self.worst,count)
        borrowed = sha256(pack([self.seed,self.n])).digest()[0]
        pre = sha256(bytes([borrowed])).digest()
        loan, meter = borrowed, 0
        for i in range(2):
            meter ^= loan
            loan ^= node
            meter ^= loan
            loan ^= node
            if i == 0:
                message = meter
        check(not meter and message == node and loan == borrowed and
              sha256(bytes([loan])).digest()==pre, "Failed restoration")
        self.trace.update(pre+bytes([message]))
        self.n += 1
        return message

    def receive(self, symbol, context):
        return self.decoding[symbol][pack(context).decode("ascii")]


def apply(name, program, rows, pairs, seed):
    if program is None:
        return None
    plan = Runtime(program,*CAPS[name], seed)
    memory = {}
    for features, context, truth in rows:
        symbol = plan.send(lambda k: features[k])
        check(memory.setdefault(features,symbol)==symbol, "Context leaked")
        check(plan.receive(symbol,context)==truth, "Incorrect sender")
    base = dict(inputs=len(memory), rows=plan.n, reads=plan.reads,
                depth=plan.worst, symbols=len(plan.decoding), bytes=len(pack(program)))
    if not name.startswith("clock"):
        base["phase_trials"] = bind().tape_check(name, plan, pairs)
    return dict(base, transmissions=plan.n, receipt=plan.trace.hexdigest())


def run(write,pin):
    raw = (HERE/"senders.holo").read_bytes()
    data = open_record(raw,pin,KIND)
    bank, history = policy_bank()
    check(wrap(KIND,data)==raw and data["parent"]==PIN and data["outside"]==OUTSIDE and
          data["runtime"]==hashes(*FILES) and data["proof"]==proof() and
          data["policies"]==ident(bank) and data["evidence"]==history, "Broken conditions")
    # The reference solver stays out of the discovery process.
    book = (LAB/"_refactor/handoff.json").read_bytes()
    check(digest(book)==REFERENCE, "Reference changed")
    reference = decode(book)["tasks"]
    subprocess.run([sys.executable,"-IB","_refactor/handoff_study.py","--check"],cwd=LAB,check=True)
    pairs, panels = tasks()
    records, tab = {}, {}
    for i, (name, rows) in enumerate(panels):
        entry = data["discoveries"][name]
        check((reference[name]["reads"], reference[name]["symbols"])==CAPS[name], "Wrong budget")
        check(entry["conditions"]==ident(rows) and entry==exercise(i,name,rows,bank), "Replay changed")
        if name.startswith("clock"):
            direct = clock_rows(int(name[-1]))
            check(Counter(direct)==Counter(rows), "Moment disagreement")
            rows = direct
        detail = {}
        for arm in ARMS:
            out = entry["canonical"][arm]
            receipt = apply(name,out["program"],rows,pairs,pin+name)
            trials = [r["records"][arm] for r in entry["sensitivity"]]
            detail[arm] = dict(readable=out["readable"], delivery=receipt,
                               attempts=out["attempts"], work=out["work"], leaves=out["leaves"],
                               shuffled=sum(t[1] for t in trials), depth_only=sum(t[0] for t in trials))
        records[name]=detail
        tab[name] = [int(detail[k]["delivery"] is not None) for k in ARMS]
        print(name,tab[name], flush=True)
    totals = list(map(sum,zip(*tab.values(),strict=True)))
    wins = [name for name, ok in tab.items() if ok[-1] > ok[0]]
    losses = [name for name, ok in tab.items() if ok[-1] < ok[0]]
    passed = len(wins)>=2 and not losses
    print("Total", totals, "wins", wins, "losses", losses, "passed", passed, flush=True)
    result = dict(hashes=hashes(*FILES,"senders.holo"), reference=REFERENCE, outside=OUTSIDE,
                  programs=bank, arms=ARMS, reference_verified=len(reference), tasks=records,
                  discoveries=totals, wins=wins, losses=losses, passed=passed)
    save("scores.json",result,write)


if __name__ == "__main__":
    run(*cli(1))
