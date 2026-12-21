"""Plot the conditional center bounds and an explicit rival.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot278.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure the fourth prime power separately and test two-point support
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 existing numerical seed intervals, no new bands
OFF-FRAME: conditional identification by normalized even-sector inversion
"""
import json
from math import log10,sqrt
from pathlib import Path
from fractions import Fraction as F
from audit278 import model,check
from peel227 import mode,save


def render():
    d = json.loads(Path("score278.json").read_bytes())
    bank = {w["id"]:w for k in range(3) for w in
            json.loads(Path(f"powers278_{k}.json").read_bytes())["rows"]}
    ink,sub,green,red,line = "#162940","#51647a","#007e73","#bd4a25","#dae3ec"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 614" width="1280" height="614">',
           '<rect width="1280" height="614" fill="#fbfcfe"/>',
           '<g font-family="DejaVu Sans,sans-serif">']
    def text(x,y,value,size=16,tone=ink,bold=False,anchor="start"):
        weight = 700 if bold else 400
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                   f'fill="{tone}" font-weight="{weight}">{value}</text>')
    def bar(x,y,a,b,color=line,width=1):
        svg.append(f'<path d="M{x:.2f} {y:.2f} L{a:.2f} {b:.2f}" stroke="{color}" stroke-width="{width}"/>')
    def dot(x,y,r,color):
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')
    text(45,43,"PRIMON    /    STUDY 278       +       76 PICARD LEVELS",15,green,True)
    text(45,89,"How much weight can hide between two branches?",34,ink,True)
    text(45,126,"Conditional upper bound within a quarter standard deviation of the mean",18,sub)
    x = lambda i: 159+i*8.5
    y = lambda u: 182-46*log10(u)
    for k in range(-6,1):
        a = y(10**k)
        bar(151,a,805,a,ink if k==-2 else line,1.6 if k==-2 else 1)
        text(137,a+5,("%.4f"%(100*10**k)).rstrip("0").rstrip(".")+"%",14,ink,k==-2,"end")
    for i in (0,10,20,30,40,50,60,70,75):
        text(x(i),514,i,14,sub,False,"middle")
    for row in d["rows"]:
        i = row["id"]
        H = F(row["H"][1],d["scale"])
        cap = H/(H+F(15,16)**2)
        dot(x(i),y(float(cap)),4,green if cap<F(1,100) else red)
        if i in (48,57,68):
            text(x(i),y(float(cap))-11,i,14,red,True,"middle")
    text(150,549,"Archived level ID",15,sub)
    dot(355,543,5,green)
    text(368,549,"55 exclude 1%",16,green,True)
    dot(552,543,5,red)
    text(565,549,"21 admit 1%",16,red,True)
    bar(843,160,843,550)
    text(878,187,"Level 57",22,ink,True)
    text(878,215,"Both fit all 11 coefficient intervals.",16,sub)
    w = d["rows"][57]["witness"]
    c = [[F(z,d["scale"]) for z in t] for t in bank[57]["coeff"]]
    check(model(c,F(w["mean"]),F(w["variance"]))[2]>=F(1,3))
    for base,tone,vals,label in [(345,green,[-1,1],"Two branches"),
                                (487,red,[-sqrt(1.5),0,sqrt(1.5)],"Three branches")]:
        text(878,base-88,label,16,tone,True)
        bar(885,base,1228,base,sub)
        for z in vals:
            a = 1056+111*z
            b = base-112/len(vals)
            bar(a,base,a,b,tone,3)
            dot(a,b,5,tone)
            text(a,b-11,"1/"+str(len(vals)),14,tone,True,"middle")
        for z in (-1,0,1):
            text(1056+111*z,base+21,z,14,sub,False,"middle")
    text(1056,549,"Standardized anchor value",15,sub,False,"middle")
    text(45,592,"The bounds assume a common positive law. The examples match finite intervals. Neither establishes a physical branch count.",15,sub)
    return ("\n".join(svg)+"\n</g></svg>\n").encode("ascii")


if __name__=="__main__":
    save("CENTER278.svg",render(),mode())
