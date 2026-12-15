"""Keep row handles inside the solver. Ship only charged comparison readings.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"acquiring_from_zero"
sys.path.insert(1,str(PARENT))
from transfer48 import (require,pack,open_record,move,transition,envelope,digest,pin,
                        vote,transform,fetch as previous,checksum,historical,pick,halves,
                        checked,PRIMARY,LONG,window,logs)
from evidence44 import exposed,START,orders,PREFIX
from bench42 import port,solve
from contrast49 import read

PREV = "70da94a22094b86391c2b271ccd122471050299ae93483633fadaf3548a6223f"


def lineage():
    from ninth48 import load
    learner,plan,params,ref = load()
    require(ref==PREV,"unexpected inherited reader")
    return learner,plan,params


def seal(name,obj,mode):
    require(mode in ("record","check"),"mode")
    payload = json.loads(pack(obj))
    kind = "compass.relate."+name
    raw = envelope(kind,payload,[transition({},payload,"learn a measurement",0)],
                   "recover a relation under opaque names")
    block,proof = move(raw)
    ref = digest(block)
    require(block==raw and proof["restored"] and proof["pre_hash"]==proof["post_hash"]
            and open_record(block,ref,kind)==payload,"packet integrity")
    for ext,data in ((".holo",block),(".sha256",(ref+"\n").encode())):
        path = HERE/(name+ext)
        if mode=="record" and not path.exists():
            with path.open("xb") as stream:
                stream.write(data)
        require(path.read_bytes()==data,"record drift "+name)
    print(name,ref,len(raw),flush=True)


def fetch(name):
    block,proof = move((HERE/(name+".holo")).read_bytes())
    ref = (HERE/(name+".sha256")).read_text().strip()
    require(proof["restored"] and digest(block)==ref,"damaged record")
    return open_record(block,ref,"compass.relate."+name),ref


def paid(job,a,s,f,code,rule):
    h,op = port(*job)
    _,bill,_,_,_,_,site = solve(code,rule,a,h,op)
    require((sum(bill),site,bill[2])==(f,s,op.calls),"wrong solver receipt")
    return h


def practice(atoms,base):
    trails,costs = logs(base)
    code,rule,*_ = historical()
    streams = []
    meter = Counter()
    for idx in exposed():
        seed = START+10*idx
        material = halves(seed,PREFIX,code,rule)
        for k,sides in orders(seed):
            if k not in PRIMARY:
                continue
            jobs,book = pick(material,sides[:PREFIX])
            stream = []
            for t,(a,s,f,x) in enumerate(trails[len(streams)]):
                require((book[t][2][a],book[t][3][a])==(f,s),"not previously paid")
                meter["apply"] += 3*len(atoms)
                for site,fee,rel in atoms:
                    if not x and (site,fee)==(s,f):
                        x = rel*(2*a-33)
                obs = []
                if not x:
                    h = paid(jobs[t],a,s,f,code,rule)
                    meter.update(reopens=1,solver=f)
                    # Every eligible pair, even on rows later refused by the teacher.
                    for i,j in combinations(range(len(h)),2):
                        v,tests = read(h,(i,j))
                        meter.update(proposals=1,equalities=tests,handle_reads=2*tests)
                        if v:
                            obs.append([i,j,v])
                stream.append([x,obs])
            streams.append(stream)
    require(len(streams)==51 and all(len(r)==639 for r in streams),"logs")
    return streams,dict(earlier=costs,calibration=meter)
