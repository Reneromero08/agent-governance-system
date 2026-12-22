"""Show the paired parity predictions and how often unrelated levels share a chamber.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh plot294.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict even Hecke structure and local Euler factors from fresh odd Picard modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 51.1 <= r < 54.1
OFF-FRAME: finite numerical spectral fits and three split primes
"""
from pathlib import Path
from io import BytesIO
from itertools import combinations
import json
import sys
from PIL import Image,ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check
from plot284 import font


def draw():
    report = json.loads(Path("score294.json").read_bytes())
    audit = json.loads(Path("audit294.json").read_bytes())
    cases = report["cases"]
    n = len(cases)
    f = report["facts"]
    null = f["null"]
    ink,gray,bg,teal,blue,orange,pale = "#102d41","#465e6d","#f9f8f1","#00675c","#305583","#b84520","#dce7e6"
    image = Image.new("RGB",(2480,1880),bg)
    d = ImageDraw.Draw(image)
    def txt(x,y,s,n=16,b=False,color=ink,anchor="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=color,anchor=anchor)
    txt(44,37,"PRIMON    /    FRESH PICARD SPECTRUM                              STUDY 294    /    51.1 TO 54.1",15,True,teal)
    txt(44,94,"The odd wave predicted all 20 even orderings",35,True)
    txt(44,142,"Each square compares an odd prediction with an independently fitted even candidate, both sorted by r.",18,False,gray)
    txt(44,196,"Even candidate",17,True)
    txt(570,196,"Odd prediction   \u2192",16,False,gray,"rm")
    for j,c in enumerate(cases):
        u,v = 107+24*j,239+29*j
        if j%4==0 or j==19:
            txt(u,217,str(j+1),13,False,gray,"mm")
        txt(86,v,f'{c["r"]:.3f}',14,False,gray,"rm")
        for k,p in enumerate(cases):
            equal = p["predicted"][2]==c["observed"][2]
            col = teal if equal and j==k else orange if equal else pale
            x = 107+24*k
            d.rounded_rectangle((2*x-20,2*v-24,2*x+20,2*v+24),radius=5,fill=col)
    txt(43,840,"Green   same level",16,True,teal)
    txt(255,840,"Orange   different levels, same order",16,True,orange)
    txt(636,202,"What the order separates",24,True)
    total = len(list(combinations(cases,2)))
    for j,(p,title) in enumerate(zip(f["partitions"],["Cross signs","Add magnitude ranks","Full order"])):
        y = 257+j*78
        txt(637,y,title,18,True)
        txt(1184,y,f'{p["separated"]} / {total} pairs',18,True,teal,"rm")
        d.rectangle((1274,2*y+36,2366,2*y+62),fill=pale)
        d.rectangle((1274,2*y+36,1274+int(1092*p["separated"]/total),2*y+62),fill=teal if j==2 else blue)
    txt(636,495,"Two checks against random directions",22,True)
    txt(636,548,"Matching the correct level",17,True)
    txt(636,586,f'{null["paired"]} observed     /     {null["paired_null_mean"]:.2f} expected     /     {null["paired_max"]} maximum',17,False,teal)
    txt(636,617,"Maximum over 9,999 independent random panels.",16,False,gray)
    txt(636,683,"Different levels sharing an order",17,True)
    p = audit["isotropic"]
    txt(636,722,f'{null["collisions"]} observed     /     {p["expected"]:.2f} expected',18,True,orange)
    txt(636,758,f'{100*p["lower"]:.1f}% of random panels have this few collisions or fewer.',16,False,gray)
    txt(636,818,"The two sectors share the same spectral locations.",16,False,gray)
    txt(636,846,"The random comparison uses independent directions.",16,False,gray)
    txt(44,904,"Numerical candidates   /   Gaussian prime norms 5, 13 and 17   /   No artificial gain or digitization",17,False,ink)
    buf = BytesIO()
    image.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    data = draw()
    path = Path("PARITY294.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(data)
    check(data==path.read_bytes(),"chart")
