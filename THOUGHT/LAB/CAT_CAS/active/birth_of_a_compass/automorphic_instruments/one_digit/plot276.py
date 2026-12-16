"""Visual explanation of calibration and the finite relative-gain obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh plot276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from functools import cache
from io import BytesIO
from math import expm1
from PIL import Image,ImageDraw,ImageFont
from grade276 import load,mode,save,E,T


def render():
    g,w = load("grade"),load("wall")
    example = next(a for a in w["attempts"] if a["all_admit_overlap"])
    lo,hi = [x/T for x in example["shift"]]
    cost = g["stages"]
    drift = 100*expm1(g["twice_drift_ticks"][0]/(2*T))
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


    aqua = "#E0F4EE"
    label(48,30,"COMPASS    /    STUDY 276",19,jade,True)
    label(1552,30,"76 ARCHIVED LEVELS    /    2,850 EQUAL SUMS",19,jade,True,"ra")
    label(46,68,"The wave can calibrate its own instrument",48,ink,True)
    label(49,141,"The Compass found 52 switch commands that expose the relative gain without knowing the wave amplitude.",23,gray)
    rect(44,198,917,908,white,18)
    rect(940,198,1556,908,white,18)
    label(76,224,"Send the same sample down both paths",29,ink,True)
    label(76,276,"The split happens before amplification. Exchanging the detector",21,gray)
    label(76,307,"ports removes their stable bias. The unknown sample cancels.",21,gray)
    def arrow(x,y,xx,color):
        stroke(x,y,xx-4,y,color,3)
        d.polygon([(2*xx,2*y),(2*xx-20,2*y-12),(2*xx-20,2*y+12)],fill=color)
    rect(77,408,238,480,ink,10)
    label(157,444,"Sample  x",22,white,True,"mm")
    stroke(238,444,291,444,ink,3)
    stroke(291,389,291,499,ink,3)
    dot(291,444,5,ink)
    for i,(letter,tone) in enumerate([("A",jade),("B",blue)]):
        y = 389+110*i
        arrow(291,y,331,ink)
        rect(332,y-33,474,y+33,tone,10)
        label(403,y,"Gain "+letter,21,white,True,"mm")
        arrow(475,y,530,tone)
        label(578,y,letter+" x",26,tone,True,"mm")
        stroke(620,y,650,y,ink,2)
    stroke(650,389,650,499,ink,2)
    arrow(650,444,696,ink)
    rect(697,408,880,480,aqua,10)
    label(788,444,"log(A/B)",26,jade,True,"mm")
    stroke(76,566,882,566,line)
    label(76,593,"Why wave 1 + wave 3 can pass for wave 3",26,ink,True)
    label(76,642,"Each bar shows a range of gain differences the two explanations",20,gray)
    label(76,671,"can share. The ranges never meet.",20,gray)
    def xx(z):
        return 238+630*(z+0.06)/0.34
    for i,txt,a,b,c in [(0,"Passive",lo,hi,rust),(1,"Control",-2*E/T,2*E/T,jade)]:
        y = 741+62*i
        label(78,y,txt,20,ink,True,"lm")
        stroke(238,y,868,y,line,2)
        rect(xx(a),y-16,xx(b),y+16,c,5)
        label((xx(a)+xx(b))/2,y,"%.3f to %.3f"%(a,b),15,white,True,"mm")
    for v in (0,.05,.10,.15,.20,.25):
        label(xx(v),845,"%.2f"%v,17,gray,False,"mm")
    label(549,879,"Difference in log gain between rival explanations",17,gray,False,"mm")
    label(974,224,"How many controls are needed?",27,ink,True)
    label(974,276,"Only one reading may be arbitrary. Each rival",20,gray)
    label(974,306,"can blame a different reading.",20,gray)
    label(974,367,"Controls",18,gray,True)
    label(1099,367,"Rival pairs left",18,gray,True)
    label(1523,367,"Sums cleared",18,gray,True,"ra")
    for i,row in enumerate(cost):
        y = 436+i*75
        v = row["weak"]
        if not v:
            rect(963,y-31,1532,y+31,aqua,8)
        label(1012,y,str(i),23,ink,True,"mm")
        if v:
            rect(1099,y-12,1099+v*15,y+12,rust,4)
        label(1114+v*15,y,str(v),20,rust if v else jade,True,"lm")
        label(1516,y,format(row["robust"],","),24,ink if v else jade,True,"rm")
    stroke(973,711,1520,711,line)
    label(975,745,"Three controls are necessary here.",24,ink,True)
    label(975,793,"With two, one rival can blame the first",21,gray)
    label(975,826,"and the other can blame the second.",21,gray)
    label(975,859,"Three leave a shared clean comparison.",21,gray)
    rect(44,931,1556,1059,ink,17)
    for x,value,desc in [(78,"1,768","Passive settings checked"),(530,"184,338","Raw replacements tested"),(1006,"+%.2f%%"%drift,"First possible upward drift failure")]:
        label(x,943,value,37,white,True)
        label(x,1002,desc,20,"#D8ECE8")
    label(48,1081,"The drift test lets each explanation change its relative gain between calibration and measurement. Finite archive only.",20,gray)
    buf = BytesIO()
    im.resize((1600,1130),Image.Resampling.LANCZOS).save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    save("GAUGE276.png",render(),mode())
