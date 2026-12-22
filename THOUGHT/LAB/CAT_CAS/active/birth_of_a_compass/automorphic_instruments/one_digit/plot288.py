"""Explain one gain and one loss using the actual six reply symbols.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from io import BytesIO
from pathlib import Path
import json
import sys
from PIL import Image,ImageDraw

from design282 import check
from plot284 import font


def draw():
    read = lambda name:json.loads(Path(name+"288.json").read_bytes())
    r = read("events")
    panels = list(r["panels"].values())
    audit = list(read("audit").values())
    bg,ink,gray,teal,rust,pale = "#faf9f4","#122c40","#455e6b","#006e66","#a73c20","#dce9e7"
    im = Image.new("RGB",(2420,1820),bg)
    d = ImageDraw.Draw(im)

    def txt(x,y,s,n=16,b=False,c=ink,a="lm"):
        d.text((2*x,2*y),s,font=font(n,b),fill=c,anchor=a)

    def line(x,y,u,v,c,w=1):
        d.line((2*x,2*y,2*u,2*v),fill=c,width=2*w)

    txt(46,41,"STUDY 288     /     PRIMON                                        COMPASS   +   EIGENBUDDY",15,True,teal)
    txt(44,96,"An inconclusive reading can separate two waves",34,True)
    txt(46,141,"All six tests in hindsight, with a known primary and two possible secondary waves.",19,False,gray)
    labels = ["5","13","17","5\u00b713","5\u00b717","13\u00b717"]
    for x,item,i,title,color in [(46,"gained",0,"pairs separated",teal),(632,"lost",1,"pairs merged",rust)]:
        a,b,c,s,t,u,v = audit[i]["examples"][item]
        txt(x,206,f'{sum(p["masks"][item] for p in panels)} {title}',26,True,color)
        txt(x,248,f'Primary {a}    /    Secondaries {b} and {c}',17)
        for k,label in enumerate(labels):
            txt(x+181+k*62,293,label,15,True,gray,"mm")
        for j,row in enumerate((s,t,u,v)):
            y = 330+42*j+21*(j//2)
            txt(x,y,("Signs" if j<2 else "Observed")+f"    {(b,c)[j%2]}",16,False,gray)
            for k,z in enumerate(row):
                xx = x+181+k*62
                changed = row[k]!=(t,s,v,u)[j][k]
                d.rounded_rectangle((2*xx-54,2*y-34,2*xx+54,2*y+34),radius=10,
                                    fill=color if changed else pale)
                txt(xx,y,"+" if z==1 else "\u2212" if z else "?",19,True,"white" if changed else ink,"mm")
    txt(46,533,"Colored cells differ within a pair. A question mark means the interval includes zero. The first three columns are variances.",16,False,gray)
    line(46,567,1162,567,gray)
    txt(46,611,"Live choice after one reading",25,True)
    txt(46,652,"Average wrong rivals left after the second test. Lower is better.",17,False,gray)
    for x,label in [(757,"9 candidates"),(1042,"10 candidates")]:
        txt(x,651,label,16,True,ink,"mm")
    for i,label in enumerate(["Restored weights","Strongest simple rule per panel","Eigenbuddy with feedback","Best choice in hindsight per block"]):
        y = 698+43*i
        c = teal if i==2 else ink
        txt(46,y,label,19,i==2,c)
        for x,p in zip([757,1042],panels):
            m = ["frozen",p["baseline"],"learner","oracle"][i]
            txt(x,y,f'{p["losses"][m]/p["episodes"]:.3f}',20,i==2,c,"mm")
    txt(46,877,"Neither panel cleared the required 0.05 gain over its strongest simple rule. Synthetic 99:1 mixtures on archived levels.",16,False,gray)
    buf = BytesIO()
    im.save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    raw = draw()
    path = Path("MASK288.png")
    if sys.argv[1:]==["--write"]:
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"chart")
