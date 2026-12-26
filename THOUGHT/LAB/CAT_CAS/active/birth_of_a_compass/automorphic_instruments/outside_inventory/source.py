"""Use direct ideal characters to generate the signed challenges.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: expose missing arithmetic waves and challenge them by signed prime readings
OFF-FRAME: ideal class wave in Q(sqrt(-12451)), finite order ray characters and a declared twist family
"""
from core import *
import secrets


def draw(family,questions):
    need(Path("frozen.sha256").is_file(),"question seal")
    bits=load("target")["bits"] if "--check" in sys.argv else secrets.randbits(family["dimension"])
    change=0
    for j in signs(bits):
        change^=family["kernel"][j]
    reference_aux=decode(family)
    hidden=[(auxiliary(p),(-e)%4 if change>>i&1 else e)
            for i,(p,e) in enumerate(family["local"]) if e]
    table=old()
    def pair(p):
        return [reference(table,p,aux) for aux in (reference_aux,hidden)]
    asked=[pair(p) for p,w in questions["chosen"]]
    held=[pair(p) for p,w in questions["held"]]
    public=dict(asked=asked,baseline=[a for a,b in held])
    key=dict(bits=bits,change=change,answers=[b for a,b in held])
    save("target",key)
    save("replies",public)


if __name__=="__main__":
    draw(load("family"),load("questions"))
