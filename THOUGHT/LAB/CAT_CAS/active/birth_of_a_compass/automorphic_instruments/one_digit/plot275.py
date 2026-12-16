"""Same shape, different changes of scale. Use the frozen archive only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot275.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize a robust measurement code from the unresolved records
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: changed mixing of the same spatial inputs under bounded error
"""
from functools import cache
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont
from grade275 import read, save, mode
from gain275 import profiles


def render():
    data = read("taps")
    m,p,groups = profiles(data)
    patch = read("extend")
    primary = read("grade")
    ink, gray, jade, rust = "#102F43", "#465E70", "#006F65", "#B34316"
    line, paper, white = "#CDDEDE", "#F3F8F7", "#FFFFFF"
    im = Image.new("RGB", (3200, 2260), paper)
    d = ImageDraw.Draw(im)
    @cache
    def font(size, bold):
        name = "DejaVuSans" + ("-Bold" if bold else "") + ".ttf"
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+name, size*2)
    def label(x, y, txt, sz=21, color=ink, bold=False, anchor="la"):
        d.text((2*x, 2*y), txt, font=font(sz, bold), fill=color, anchor=anchor)
    def rect(x, y, xx, yy, c, r=0):
        d.rounded_rectangle((2*x, 2*y, 2*xx, 2*yy), 2*r, fill=c)
    def stroke(x, y, xx, yy, c, width=1):
        d.line((2*x, 2*y, 2*xx, 2*yy), fill=c, width=2*width)
    def dot(x, y, r, c):
        d.ellipse((2*x-2*r, 2*y-2*r, 2*x+2*r, 2*y+2*r), fill=c)

    blue = "#3B5198"

    label(50,30,"COMPASS    /    STUDY 275",19,jade,True)
    label(1550,30,"76 ARCHIVED LEVELS    /    ONE ARBITRARY BAD READING",18,jade,True,"ra")
    label(48,68,"How a second wave hides in a change of scale",48,ink,True)
    label(50,141,"Six settings broke all 719 old ties. Two more repaired the 11 misses among the other 2,131 mixtures.",24,gray)
    rect(45,201,750,906,white,18)
    rect(774,201,1555,906,white,18)
    label(78,225,"One mixture that fooled six settings",28,ink,True)
    label(78,276,"Wave 1 + wave 3 looks like a scaled copy of wave 3.",21,gray)
    stroke(81,335,119,335,blue,4)
    label(131,335,"Mixture",19,blue,True,"lm")
    dot(263,335,6,rust)
    label(280,335,"Fitted multiple of wave 3",19,rust,True,"lm")
    for k,g in enumerate(groups):
        y = 373+211*k
        scale = g["scale_ppm"]/1e6
        label(78,y,"Height %d/\u221a13"%g["y"],22,ink,True)
        label(706,y,"Scale %.3f\u00d7"%scale,23,rust,True,"ra")
        indices = g["indices"]
        unit = 64/max(abs(m[i]) for i in indices)
        for j in (0,1):
            center = y+107
            def X(i):
                return 88+330*j+23*i
            stroke(X(0),center,X(12),center,line,2)
            label(X(6),center+80,("3 + 2i","3 \u2212 2i")[j],16,gray,True,"mm")
            ids = indices[j*13:j*13+13]
            for a,(u,v) in enumerate(zip(ids,ids[1:])):
                stroke(X(a),center-m[u]*unit,X(a+1),center-m[v]*unit,blue,3)
            for a,i in enumerate(ids):
                dot(X(a),center-scale*p[i]*unit,5,white)
                dot(X(a),center-scale*p[i]*unit,3.6,rust)
    stroke(76,797,718,797,line)
    label(78,818,"13 positions per trace. Each row has its own scale.",21,gray)
    label(78,850,"The shapes agree closely. The fitted scales differ.",21,gray)
    label(810,225,"Which comparisons tell them apart?",28,ink,True)
    label(810,276,"12 rival explanations across 11 mixtures. Each needs",21,gray)
    label(810,306,"three independent settings that rule out the single.",21,gray)
    def col(k):
        return 1082+51*k+14*(k>=6)
    label(813,374,"Sum",18,gray,True,"lm")
    label(1018,374,"Single",18,gray,True,"rm")
    label(1502,374,"Total",18,gray,True,"mm")
    for j in range(8):
        label(col(j),374,str(j+1),19,blue if j>=6 else jade,True,"mm")
    for i,edge in enumerate(patch["edges"]):
        x,y = edge["pair"]
        h = 411+i*33
        highlight = (x,y,edge["single"])==(1,3,3)
        if highlight:
            rect(800,h-16,1530,h+16,"#FFE8D7",6)
        label(813,h,"%d + %d"%(x,y),20,rust if highlight else ink,highlight,"lm")
        label(1009,h,str(edge["single"]),20,rust if highlight else ink,highlight,"rm")
        for k in range(8):
            fill = blue if k>=6 else jade if k in edge["distinct"] else "#DFE9EC"
            rect(col(k)-19,h-11,col(k)+19,h+11,fill,4)
        label(1502,h,str(2+len(edge["distinct"])),19,ink,True,"mm")
    for x,c,t in ((813,jade,"Frozen"),(966,blue,"Added"),(1103,"#DFE9EC","Overlaps")):
        rect(x,821,x+22,839,c,3)
        label(x+31,830,t,18,gray,True,"lm")
    label(811,862,"Only settings 4, 7 and 8 compare different heights.",20,gray)
    rect(45,927,1555,1053,ink,16)
    for k,(x,txt,cap) in enumerate([
            (84,"%d / 719"%primary["old"]["counts"]["robust"],"Old ties broken by six settings"),
            (580,"0 / 682","Same-height options for the marked row"),
            (1133,"2,850 / 2,850","After adding two settings")]):
        label(x,940,txt,36,white,True)
        label(x,1003,cap,20,"#D5E9E6")
    label(50,1076,"Finite equal sums. Signed inputs within 0.000002, logs within 0.012. Relative gain must be calibrated before mixing.",20,gray)
    buf = BytesIO()
    im.resize((1600,1130),Image.Resampling.LANCZOS).save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    save("HEIGHT275.png",render(),mode())
