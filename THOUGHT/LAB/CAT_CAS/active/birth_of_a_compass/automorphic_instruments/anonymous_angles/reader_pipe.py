"""Child process. Restrict the five manifest-checked programs to in-memory IO.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer shared angular recurrence and forecast withheld infinite Hecke waves on unfamiliar fields
OFF-FRAME: integer Dirichlet frequencies, bounded log coefficients and quadratic grammar, then a declared class-one model
"""
from common_a import *
from hashlib import sha256
import common_a,io,contextlib,fractions
stages=["listen","learn","predict","decode","extend"]
sources={}
for manifest in ("blind","model","continuation"):
    for row in Path(manifest+".sha256").read_text().splitlines():
        sha,name=row.split()
        if name.endswith(".py"):
            content=Path(name).read_bytes()
            need(sha256(content).hexdigest()==sha,"source drift")
            sources[name[:-3]]=compile(content,name,"exec")
need(set(stages)==set(sources),"all stages")
def deny(event,args):
    if event=="open":
        raise PermissionError("no files after launch")
sys.addaudithook(deny)
tape=json.loads(sys.stdin.read())
need(set(tape)=={"sigma","step","scale","error","samples"},"raw tape only")
store={"gas":tape}
def allow(names,out):
    global allowed,output
    allowed=names
    output=out
def fetch(name):
    need(name in allowed,"stage read")
    return json.loads(json.dumps(store[name]))
def record(name,x):
    need(name==output and name not in store,"stage write")
    store[name]=x
common_a.guard=allow
common_a.load=fetch
common_a.save=record
with contextlib.redirect_stdout(io.StringIO()):
    for stage in stages:
        allowed,output=[],None
        exec(sources[stage],{"__name__":"__main__"})
print(json.dumps([store["forecast"],store["predicted"]]))
