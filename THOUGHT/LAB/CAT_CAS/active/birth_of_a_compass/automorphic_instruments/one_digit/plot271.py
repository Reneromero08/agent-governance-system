"""Plot a certified pair and compare the numerical transfer counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families
"""
from functools import cache
from io import BytesIO
from PIL import Image,ImageDraw,ImageFont
from grade254 import load
from peel227 import save,mode,need


def render():
    rows=load("tight271.json")["rows"]
    scores=load("grade271.json")["scores"]
    c=load("compass271.json")
    w=next(x for x in c["comparisons"][0]["conflicts"] if x["ids"]==[8,11])["common"]/c["unit"]
    need(c["comparisons"][c["selected"]]["channel"]=="8_7" and c["selected"]==3,"Choice")
    ink,slate="#142d42","#466175"
    green,teal,red="#007569","#479E9B","#B64615"
    paper,rule,quiet="#F6FAF9","#D7E3E3","#E7F3F0"
    im=Image.new("RGB",(3200,2250),paper)
    draw=ImageDraw.Draw(im)
    @cache
    def font(size,b):
        face="DejaVuSans"+("-Bold" if b else "")
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/"+face+".ttf",2*size)
    def label(xx,y,t,size=21,c=ink,b=False,a="la"):
        draw.text((2*xx,2*y),t,font=font(size,b),fill=c,anchor=a)
    def line(x,y,X,Y,c,w=1):
        draw.line((2*x,2*y,2*X,2*Y),fill=c,width=round(2*w))
    def box(x,y,X,Y,c,r=0):
        draw.rounded_rectangle((2*x,2*y,2*X,2*Y),radius=2*r,fill=c)
    def dot(x,y,r,c):
        draw.ellipse((2*(x-r),2*(y-r),2*(x+r),2*(y+r)),fill=c)
    label(56,29,"COMPASS     /     STUDY 271",20,green,True)
    label(1544,29,"PICARD WAVES     /     NO NEW BANDS",20,green,True,"ra")
    label(53,67,"Two waves, opposite signs, one shared reading",47,ink,True)
    label(56,139,"Both measurements use 7 and 7 + 98.31i. Changing angular order separates waves 8 and 11.",25,slate)
    for j,(key,title) in enumerate([("64_7","Order 64    /    Original"),("8_7","Order 8    /    Chosen by Compass")]):
        left=45+768*j
        box(left,205,left+742,572,"white",20)
        label(left+27,231,title,26,ink,True)
        label(left+27,282,"Wave    Sign at norm 13",17,slate)
        label(left+550,282,"Log difference",17,slate)
        X=lambda z:left+216+(z+.4)*478/.8
        for z in (-.4,-.2,0,.2,.4):
            line(X(z),321,X(z),470,rule,2 if not z else 1)
            label(X(z),481,("%+.1f"%z if z else "0"),18,slate,False,"ma")
        for y,i,hue,soft in [(354,8,green,"#B0DAD2"),(432,11,red,"#F7C9AB")]:
            row=rows[i-4]
            need((row["mode13"][0]>0)==(i==8),"Opposite signs")
            label(left+33,y,"ID %d"%i,21,ink,True,"lm")
            label(left+159,y,"+" if i==8 else "\u2212",31,hue,True,"mm")
            a,b=[x/c["unit"] for x in row["contrasts"][key][0]]
            line(X(-.4),y,X(.4),y,rule)
            line(X(a-.024),y,X(b+.024),y,soft,27)
            line(X(a),y,X(b),y,hue,27)
        if not j:
            line(X(w),320,X(w),467,ink,2)
            for y in (354,432):
                dot(X(w),y,5,ink)
            note="Both can give D = %.5f."%w
        else:
            note="The noise intervals are disjoint."
        label(left+27,522,note,22,green if j else ink,True)
    label(56,596,"Dark bars enclose the infinite-wave predictions. Pale bars allow \u00b10.012 error per log reading.",21,slate)
    box(45,655,1555,1046,"white",20)
    label(73,681,"Both signs correct across 72 numerical fits",30,ink,True)
    line(925,703,969,703,green,15)
    label(982,703,"Guaranteed",19,ink,False,"lm")
    line(1175,703,1219,703,"#BAD2E2",15)
    label(1232,703,"Nominal only",19,ink,False,"lm")
    label(1520,702,"Logs",19,slate,True,"rm")
    for j,(k,name,cost) in enumerate([("archive_fixed","Frozen rules",2),("spatial8_return","First returns",3),
                                  ("14","First returns at real part 14",3),("late","Later returns",3)]):
        y=776+j*67
        n=scores[k]["nominal"]["both"][0]
        m=scores[k]["noisy"]["both"][0]
        label(75,y,name,22,ink,k=="late","lm")
        box(495,y-13,1287,y+13,"#F1F5F8",3)
        box(495,y-13,495+11*n,y+13,"#BAD2E2",3)
        if m:
            box(495,y-13,495+11*m,y+13,green,3)
        label(1310,y,"%d / %d"%(m,n),22,ink,True,"lm")
        label(1501,y,str(cost),22,ink,True,"mm")
    label(55,1074,"Later returns are exploratory. They use new model evaluations at imaginary times 7,496.33 and 2,084.89.",20,slate)
    out=BytesIO()
    im.resize((1600,1125),Image.Resampling.LANCZOS).save(out,format="PNG")
    return out.getvalue()


if __name__=="__main__":
    save("SIGNS271.png",render(),mode())
