"""Plot the crossed information identity and verify a continuous threshold witness.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot289.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate signal and precision effects on uncertainty masks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: crossed counterfactual precision profiles on the archived readouts
"""
from fractions import Fraction
from math import ceil, floor
from io import BytesIO
from pathlib import Path
import json
import sys
from PIL import Image, ImageDraw

from audit289 import endpoints
from design282 import check
from instrument287 import Q
from plot284 import font
from verify280 import PR, coefficient, panel


def witness(profiles):
    source = panel()
    widths = [Fraction(endpoints(source,p)[1][2],4*Q*Q) for p in profiles]
    def bounds(b):
        x,y = (coefficient(PR[2],source[i][1]) for i in (38,b))
        a,c = x[0]-y[1],x[1]-y[0]
        check(a*c>0,"zero contrast")
        return sorted(Fraction(99,10000)*t*t for t in (a,c))
    low,high = bounds(63),bounds(59)
    check(low[1]<min(widths)<=max(widths)<high[0],"continuous gap")
    return list(map(float,[low[1],min(widths),max(widths),high[0]]))


def draw():
    read = lambda n: json.loads(Path(n+"289.json").read_bytes())
    cross,audit = read("cross"),read("audit")
    lo,a,b,hi = witness(cross["profiles"])
    print("upper 63, min and max threshold, lower 59",lo,a,b,hi)
    bg,ink,gray,teal,blue,rust,pale = "#fcfaf4","#142b3d","#4a5e68","#006e60","#355b91","#a24424","#dee8e6"
    im = Image.new("RGB",(2440,1820),bg)
    d = ImageDraw.Draw(im)

    def txt(x,y,s,n=16,b=False,c=ink,anc="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=c,anchor=anc)

    def line(x,y,u,v,c,w=1):
        d.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)

    txt(48,44,"PRIMON    /    STUDY 289                                       76 LEVELS     /     722 PRECISION PROFILES",15,True,teal)
    txt(46,99,"What does an inconclusive reading tell us?",35,True)
    txt(48,146,"Information in six uncertainty flags, given the primary wave and the signs. Each mixture meets every profile.",17,False,gray)
    colors = [teal,blue,rust]
    for x,label,c in zip([50,369,745],["Wave identity","Precision profile","Interaction"],colors):
        line(x,207,x+21,207,c,17)
        txt(x+32,207,label,17,True)
    for n,p in enumerate(cross["panels"]):
        v = p["views"]["residual"]["summary"]["info"]
        y = 268+68*n
        txt(48,y,str(9+n)+" candidates",18,True)
        x = 219
        for k,c in zip(["wave","reader","interaction"],colors):
            w = v[k]*404
            line(x,y,x+w,y,c,44)
            txt(x+w/2,y,f"{v[k]:.2f}",14 if k=="interaction" else 18,True,"white","mm")
            x += w+3
        txt(1168,y,f'{v["total"]:.2f} bits',18,True,ink,"rm")
    txt(48,411,"One distinction that survives the entire threshold range",24,True)
    txt(48,451,"Primary 38, norm 17. The variance for 63 is always below the threshold. For 59 it is always above.",17,False,gray)
    pos = lambda v: 62+1098*v/.015
    line(62,528,1160,528,pale,6)
    line(pos(a),528,pos(b),528,blue,31)
    txt((pos(a)+pos(b))/2,528,f'All 722 thresholds lie between {floor(a*1e6)/1e6:.6f} and {ceil(b*1e6)/1e6:.6f}',16,True,"white","mm")
    for v in (lo,hi):
        line(pos(v),500,pos(v),550,teal,5)
    txt(52,576,f"63   \u2264 {ceil(lo*1e6)/1e6:.6f}",18,True,teal)
    txt(1168,576,f"59   \u2265 {floor(hi*1e6)/1e6:.6f}",18,True,teal,"rm")
    line(48,620,1172,620,gray)
    txt(48,658,"Of the 331 distinctions from Study 288",24,True)
    for n,(key,title) in enumerate([("all_views_common","Survive a common profile in every view"),
                                    ("hidden_both","Survive unknown, possibly different profiles and views"),
                                    ("global_label","Remain distinct under one consistent labeling rule")]):
        y = 712+49*n
        count = sum(p["summary"][key] for p in audit["panels"])
        txt(48,y,title,17)
        line(622,y,1070,y,pale,20)
        line(622,y,622+448*count/331,y,teal,20)
        txt(1165,y,str(count),20,True,ink,"rm")
    txt(48,875,"Synthetic 99:1 mixtures. The top panel varies output widths. The bottom panel includes all five reconstructions.",16,False,gray)
    out = BytesIO()
    im.save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    raw = draw()
    path = Path("CROSS289.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"figure")
