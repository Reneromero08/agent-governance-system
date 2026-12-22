"""Plot the six alternatives and an actual interval counterexample.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot287.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose the next single-source falsification measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from io import BytesIO
from pathlib import Path
import json
import sys

from PIL import Image, ImageDraw
from design282 import check
from instrument287 import archive, context, query, verify, Q
from plot284 import font


def draw():
    data = json.loads(Path("events287.json").read_bytes())
    panels = list(data["panels"].values())
    totals = lambda name: sum(r["scores"][name] for r in panels)
    labels = ["5","13","17","5 \u00d7 13","5 \u00d7 17","13 \u00d7 17"]
    bg,ink,gray,teal,rust,pale = "#fcfbf6","#132f40","#496171","#00756b","#a04322","#d9e8e4"
    im = Image.new("RGB",(2400,1860),bg)
    d = ImageDraw.Draw(im)

    def txt(x,y,s,n=16,b=False,c=ink,a="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=c,anchor=a)

    def line(x,y,u,v,c,w=1):
        d.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)

    txt(50,44,"PRIMON    /    STUDY 287                                       COMPASS   +   EIGENBUDDY",15,True,teal)
    txt(48,100,"Which measurement earns its place?",36,True)
    txt(50,148,f'Out of 684 mixtures, the learned choice ruled out one pure source in {totals("learner")}. '
        f'The best fixed choice reached {totals("constant4")}.',18)
    for x,t in [(50,"Prime norms"),(235,"Exclusions using this test alone"),(783,"Times chosen"),(1005,"Sole witness")]:
        txt(x,208,t,17,True,gray)
    line(50,228,1150,228,gray)
    for k,label in enumerate(labels):
        y = 258+k*42
        count = totals("constant"+str(k))
        picked,sole = (sum(p[n][k] for p in panels) for n in ("chosen","exclusive"))
        txt(50,y,label,19,True)
        line(235,y,635,y,pale,14)
        line(235,y,235+400*count/684,y,ink if not sole else teal,14)
        txt(715,y,str(count),19,True,ink,"rm")
        txt(905,y,str(picked),19,True,rust if picked else gray,"rm")
        txt(1100,y,str(sole),19,True,teal if sole else gray,"rm")
    line(50,498,1150,498,gray)
    txt(50,532,"The four tests with sole witnesses cover all 663 resolvable mixtures. No smaller set can.",19,True,teal)
    pair = (49,46)
    read = archive()
    x = context(read,pair)
    txt(50,602,"Why keep the 13 \u00d7 17 test?",25,True)
    txt(50,641,"99% level 49 and 1% level 46. Only one interval excludes zero.",17)
    scale = lambda z: 228+880*(z+.035)/.095
    for val in [-.03,-.015,0,.015,.03,.045,.06]:
        xx = scale(val)
        line(xx,674,xx,848,gray if not val else pale,2 if not val else 1)
        txt(xx,866,f"{val:g}",14,False,gray,"mm")
    for k,label in enumerate(labels):
        y = 690+k*29
        (l,h),yes = verify(x,k,query(read,pair,k))
        c = teal if yes else gray
        txt(50,y,label,16,True,c)
        lo,hi = [scale(t/(2*Q*Q)) for t in (l,h)]
        line(lo,y,hi,y,c,5)
        for z in (lo,hi):
            line(z,y-6,z,y+6,c,2)
    txt(50,905,"Conditional coefficient intervals on 38 held-out levels. The coverage calculation uses all six replies in hindsight.",15,False,gray)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    body = draw()
    p = Path("CHOICE287.png")
    if sys.argv[1:]==["--write"]:
        with p.open("xb") as f:
            f.write(body)
    check(p.read_bytes()==body,"chart")
