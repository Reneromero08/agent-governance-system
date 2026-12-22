"""Post-trial file-access replay. Run once per side in separate Python processes.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh guard296.py forecast --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[4]
DIGESTS = {
    "forecast296.json":"b34129824a03d427a2218397f938f18903f5aa0d06034d7628cba4082c27f265",
    "centers296.json":"bb1943227b2ab17813602150a17e7b15251bed2860c2e88e845ed20e2f59b17f",
    "even296.json":"3fe8d6536739d3a73bddc3aee24a741e0265b110c7445af9086801b3f8249887",
}
side = sys.argv[1]
if side not in ("forecast","even") or sys.argv[2:]!=["--check"] or LAB.name!="LAB":
    raise ValueError("forecast or even --check, Lab root required")
allowed = {ROOT/"PLAN296.md"} if side=="forecast" else {ROOT/"centers296.json"}
paths, matched, denied = set(), set(), set()


def audit(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes)):
        return
    p = Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    if not p.is_relative_to(LAB):
        return
    if not (p in allowed or p.suffix==".py" and
            (p.parent==ROOT.parent/"one_digit" or p==ROOT/(side+"296.py")
             or side=="even" and p==ROOT.parent/"picard_powers295/cosine295.py")):
        denied.add(p)
        raise PermissionError(str(p))
    paths.add(p)


def compare(path,data):
    content = (json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+"\n").encode("ascii")
    if hashlib.sha256(content).hexdigest()!=DIGESTS[path]:
        raise ValueError(path)
    matched.add(path)


sys.addaudithook(audit)
# Negative test for the guard. No target bytes should reach the process.
trap = ROOT/("even296.json" if side=="forecast" else "forecast296.json")
try:
    trap.read_bytes()
except PermissionError:
    if denied!={trap}:
        raise
    denied.clear()
else:
    raise RuntimeError("guard missed")
if side=="forecast":
    # Cut the legacy import chain entirely. Fail if any unused helper is called.
    sys.path.insert(0,str(ROOT.parent/"one_digit"))
    from design282 import check
    def forbidden(*args,**kwargs):
        raise RuntimeError("unexpected legacy helper")
    for module,names in [("bound235","load pins"),("peel227","need mode save encoded")]:
        stub = ModuleType(module)
        for name in names.split():
            setattr(stub,name,check if name=="need" else forbidden)
        sys.modules[module] = stub
    import picard230
    picard230.SEEDS = ()
    import forecast296 as task
    expected = {"forecast296.json","centers296.json"}
else:
    import even296 as task
    expected = {"even296.json"}
task.save = compare
task.run()
if denied or expected!=matched or not allowed<=paths:
    raise RuntimeError((denied,matched,paths))
print(side,"matched",sorted(matched),"Lab files",sorted(str(p.relative_to(ROOT.parent)) for p in paths))
