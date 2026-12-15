"""Draw the threshold matrix and measured rejection sequence for Study 268.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state
"""
from io import BytesIO
from functools import cache
from PIL import Image,ImageDraw,ImageFont
from grade254 import load
from peel227 import need,save,mode


def render():
    d=load("binding268.json")
    g=load("glue268.json")
    key=d["keys"]
    labels=sorted({key[j] for ts in d["decisions"] if len(ts)>1 for j in ts[0]["kept"]})
    need(len(labels)==8,"Displayed subset")
    ink="#142D42"
    jade="#007669"
    amber="#BC4F0D"
    gray="#456073"
    line="#CFDEE2"
    base="#F7FAF8"
    white="#FFFFFF"
    im=Image.new("RGB",(3200,1860),base)
    draw=ImageDraw.Draw(im)
    @cache
    def font(n,bold):
        family="DejaVuSans"+("-Bold" if bold else "")
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+family+".ttf",2*n)
    def text(x,y,s,size=21,color=ink,bold=False,anchor="la"):
        draw.text((2*x,2*y),str(s),font=font(size,bold),fill=color,anchor=anchor)
    def box(x,y,w,h,fill,r=0):
        draw.rounded_rectangle([2*x,2*y,2*(x+w),2*(y+h)],radius=r*2,fill=fill)
    text(60,36,"COMPASS    /    STUDY 268                                          PICARD WAVES     \u2022     76 SEEDS     \u00d7     76 FITS",19,jade,True)
    text(58,76,"Five local ties, one global assignment",49,ink,True)
    text(60,148,"At the first cutoff, 71 seeds had a single candidate. The other five each had two.",25,gray)
    box(55,208,665,595,white,18)
    box(744,208,801,595,white,18)
    text(86,234,"Which fits survived?",27,ink,True)
    text(86,282,"Eight affected IDs at y = 1",21,gray)
    text(102,337,"Seed",17,gray,True)
    for i,n in enumerate(labels):
        x=191+i*61
        y=389+i*46
        text(x+27,347,n,19,ink,True,"mm")
        text(137,y,n,19,ink,True,"mm")
        slots=[key[j] for j in d["decisions"][n][0]["kept"]]
        for j,m in enumerate(labels):
            ok=m in slots
            col=jade if n==m else amber if ok else "#EDF3F4"
            box(191+j*61,y-19,55,38,col,6)
            if ok:
                text(219+j*61,y,"\u2713" if n==m else "+",24,white,True,"mm")
    text(92,746,"\u2713  Correct fit",19,jade,True)
    text(311,746,"+  Additional fit",19,amber,True)
    text(779,234,"Two ways to resolve the ties",27,ink,True)
    text(779,291,"Apply the one-use rule",23,jade,True)
    text(779,335,"Fits 55, 61 and 70 are already required elsewhere.",21,ink)
    text(779,370,"Removing those three alternatives leaves",21,ink)
    text(779,409,str(g["global_count"])+" valid assignment out of "+str(g["local"])+".",29,jade,True)
    box(779,472,727,2,line)
    text(779,497,"Or test additional inversion pairs",23,ink,True)
    text(779,543,"Scale y",17,gray,True)
    text(932,543,"Incorrect fits remaining",17,gray,True)
    text(1489,543,"Unique seeds",17,gray,True,"ra")
    for j,row in enumerate(d["summary"]):
        z=603+j*47
        val=row["false"]
        text(785,z,row["y"],20,ink,False,"lm")
        if val:
            box(934,z-10,58*val,20,amber,5)
        text(950+58*val,z,val,20,amber if val else jade,True,"lm")
        text(1486,z,str(row["isolated"])+" / 76",20,jade,True,"rm")
    text(59,835,"The same observations support both checks. The one-use rule adds knowledge of the inventory.",22,ink,True)
    text(60,879,"Retrospective test of archived fits at residual 0.0001. Passing does not certify an infinite wave.",20,gray)
    buf=BytesIO()
    im.resize((1600,930),Image.Resampling.LANCZOS).save(buf,format="PNG")
    return buf.getvalue()


if __name__=="__main__":
    save("GLOBAL268.png",render(),mode())
