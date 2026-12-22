"""Enforce one phase and its Lab inputs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import hashlib
import sys
import json
import importlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]
CONFIG = {"census": ("census299","census299.json",[]),
          "plan": ("budget299","budget299.json",["PLAN299.md"]),
          "fit": ("fit299","waves299.json",[]),
          "read": ("read299","values299.json",["waves299.json"]),
          "grade": ("grade299","answers299.json",[])}
if len(sys.argv)!=3 or sys.argv[1] not in CONFIG or sys.argv[2] not in ["--write","--check"]:
    raise ValueError("plan|census|fit|read|grade --write|--check")
phase = sys.argv[1]
module,output,data = CONFIG[phase]
if Path.cwd()!=HERE or LAB.name!="LAB":
    raise ValueError("Lab root")
allowed = {HERE/x for x in [module+".py","guard299.py",*data]}
allowed.update(HERE.parent/"one_digit"/(name+".py") for name in ("design282","measure290"))
old = HERE.parent/"picard_reach298"
sys.path.insert(1,str(old))
if phase in ("grade","census"):
    allowed.add(old/"grade298.py")
    allowed.update(HERE.parent/"one_digit"/(name+".py") for name in ("levels240","scan239","picard230"))
else:
    allowed.add(old/"geometry298.py")
    if phase in ("fit","read"):
        allowed.add(old/(phase+"298.py"))
seen,blocked = set(),set()


def gate(event,args):
    if event in ("subprocess.Popen","os.system","socket.connect"):
        raise PermissionError(event)
    if event!="open" or not isinstance(args[0],(str,bytes)):
        return
    p = Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    if p.is_relative_to(LAB):
        if p not in allowed:
            blocked.add(p)
            raise PermissionError(str(p))
        seen.add(p)


sys.addaudithook(gate)
traps = {HERE/f for f in ["census299.json","answers299.json","budget299.json","values299.json","waves299.json"]} - allowed
for trap in traps:
    try:
        trap.read_bytes()
    except PermissionError:
        if blocked!={trap}:
            raise
        blocked.clear()
    else:
        raise ValueError("guard did not fire")
if phase in ("fit","read","plan"):
    import geometry298 as g
    g.LO,g.HI=62.30,64.30
    g.bank=lambda:[g.kernel(63.30+1.01*t) for t in g.NODES]
task = importlib.import_module(module)
record = task.run()
if blocked or not {HERE/x for x in data}<=seen:
    raise ValueError((blocked,seen))
record["denied_probes"] = sorted(p.name for p in traps)
record["inputs"] = {str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(seen|{HERE/"guard299.py"})}
content = (json.dumps(record,allow_nan=False,sort_keys=True,indent=1)+"\n").encode("ascii")
print("sealed",output,hashlib.sha256(content).hexdigest(),sorted(record["inputs"]))
# Only after serialization. No read-back or answer access during generation.
allowed.add(HERE/output)
if sys.argv[2]=="--write":
    with Path(output).open("xb") as f:
        f.write(content)
elif content!=Path(output).read_bytes():
    raise ValueError("replay")
