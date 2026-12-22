"""Run one phase at a time with Lab data access restricted to its inputs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard298.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict recoverability before measuring a wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

import hashlib
import sys
import json
import importlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]
CONFIG = {"plan": ("pre298","labels298.json",["PLAN298.md"]),
          "fit": ("fit298","waves298.json",[]),
          "read": ("read298","values298.json",["waves298.json"]),
          "grade": ("grade298","answers298.json",[])}
if len(sys.argv)!=3 or sys.argv[1] not in CONFIG or sys.argv[2] not in ["--write","--check"]:
    raise ValueError("plan|fit|read|grade --write|--check")
phase = sys.argv[1]
module,output,data = CONFIG[phase]
if Path.cwd()!=HERE or LAB.name!="LAB":
    raise ValueError("Lab root")
allowed = {HERE/x for x in [module+".py","guard298.py",*data]}
allowed.update(HERE.parent/"one_digit"/(name+".py") for name in ("design282","measure290"))
if phase=="grade":
    allowed.update(HERE.parent/"one_digit"/(name+".py") for name in ("levels240","scan239","picard230"))
else:
    allowed.add(HERE/"geometry298.py")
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
traps = {HERE/f for f in ["answers298.json","labels298.json","values298.json","waves298.json"]} - allowed
for trap in traps:
    try:
        trap.read_bytes()
    except PermissionError:
        if blocked!={trap}:
            raise
        blocked.clear()
    else:
        raise ValueError("guard did not fire")
task = importlib.import_module(module)
record = task.run()
if blocked or not {HERE/x for x in data}<=seen:
    raise ValueError((blocked,seen))
record["denied_probes"] = sorted(p.name for p in traps)
record["inputs"] = {str(p.relative_to(HERE.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(seen|{HERE/"guard298.py"})}
content = (json.dumps(record,allow_nan=False,sort_keys=True,indent=1)+"\n").encode("ascii")
print("sealed",output,hashlib.sha256(content).hexdigest(),sorted(record["inputs"]))
# Only after serialization. No read-back or answer access during generation.
allowed.add(HERE/output)
if sys.argv[2]=="--write":
    with Path(output).open("xb") as f:
        f.write(content)
elif content!=Path(output).read_bytes():
    raise ValueError("replay")
