"""Reconstruct the failed preflight hashes without changing the evidence.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the missing local response, completion and channel matching from complex gas measurements
OFF-FRAME: bounded gamma and reflection search, entire prime erasure, scalar global transport, calibrated complex values
"""
from pathlib import Path
from hashlib import sha256


def check(pin,s):
    if sha256(s.encode()).hexdigest()!=Path(pin+".sha256").read_text().split()[0]:
        raise ValueError(pin)


r=Path("sensor.py").read_text()
r=r[:r.index("        # Direct exponentials")]+"""        z=(s/40).exp()
        t=C(0)
        for x in vals:
            t=t*z+x
        t*=(-n*s/40).exp()/40
"""+r[r.index("        return factor*"):]
r=r.replace('if Path("keys.json").exists():','if "--check" in sys.argv:').replace('            save("keys",keys)','        save("keys",keys)')
check("generator",r)
r=r.replace("a=c*R(1).cos()","strip=R(9)/8\n    a=c*strip.cos()").replace(
    "abs(s.imag).exp()/((80*R.pi()).exp()","(strip*abs(s.imag)).exp()/((80*strip*R.pi()).exp()").replace(
    'save("keys",keys)','need(sorted(load("keys")[0])==sorted(roster()),"key reuse")\n        keys=load("keys")')
check("contour",r)
check("scoring",Path("cube_grade.py").read_text().replace("a=[1]+[0]*p","a=[1]+[0]*8"))
