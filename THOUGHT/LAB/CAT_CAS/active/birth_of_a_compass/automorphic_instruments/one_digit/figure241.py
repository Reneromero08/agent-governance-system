"""Draw the predictive regions and the measured cause of the persistent ambiguity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from io import BytesIO
from math import pi
import cairo

from bound235 import load
from forecast241 import pool,C,T,L,B
from inspect240 import columns
from screen241 import rows
from peel227 import need,save,mode

PAPER,INK,QUIET,LINE = "FAF9F5","102F3F","516776","D4DED9"
TEAL,RED,BLUE,GREY = "00766C","B64327","325794","7D8F99"


class Page:
    def __init__(self,tag,title,subtitle,scale):
        self.img = cairo.ImageSurface(cairo.FORMAT_ARGB32,round(1440*scale),round(896*scale))
        self.g = cairo.Context(self.img)
        self.g.scale(scale,scale)
        self.g.set_antialias(cairo.ANTIALIAS_BEST)
        self.color(PAPER)
        self.g.paint()
        self.text(66,57,"COMPASS     /     PRIMES AND WAVES",17,TEAL,True)
        self.text(1372,57,tag,17,QUIET,True,1)
        self.text(63,128,title,41,INK,True)
        self.text(67,177,subtitle,21)
        for y in (208,745):
            self.line(67,y,1372,y,LINE,1.4)

    def color(self,c):
        self.g.set_source_rgb(*(int(c[i:i+2],16)/255 for i in (0,2,4)))

    def text(self,x,y,t,n=18,c=INK,bold=False,align=0):
        g = self.g
        self.color(c)
        g.select_font_face("DejaVu Sans",0,int(bold))
        g.set_font_size(n)
        w = g.text_extents(t).x_advance
        need(x==0 or (x+(1-align)*w<1430 and x-align*w>5),("Overflow",t))
        g.move_to(x-align*w,y)
        g.show_text(t)

    def line(self,x,y,u,v,c=LINE,width=1,dash=()):
        self.color(c)
        self.g.set_line_width(width)
        self.g.set_dash(dash)
        self.g.move_to(x,y)
        self.g.line_to(u,v)
        self.g.stroke()
        self.g.set_dash([])

    def region(self,xy,c):
        self.color(c)
        self.g.move_to(*xy[0])
        for p in xy[1:]:
            self.g.line_to(*p)
        self.g.close_path()
        self.g.fill()

    def dot(self,x,y,r,c):
        self.g.arc(x,y,r,0,2*pi)
        self.color(c)
        self.g.fill()

    def png(self):
        b = BytesIO()
        self.img.write_to_png(b)
        return b.getvalue()


def gaps(scale=1.25):
    f = load("forecast241.json")["groups"]["mixed"]
    a = load("adversary241.json")["results"]["mixed"]["witnesses"]
    s = load("screen241.json")["results"]["mixed"]
    refs = pool("mixed")
    need(s["buys"]==f["alarms"]["ideal"]==f["alarms"]["neighbors"],"Different predictions")
    p = Page("WAVE FORECAST     /     241",
        "Two gaps predicted all four requests for probe 6",
        "Of 59,136 mixed triples, just 32 passed the first spread test. Each dot is one of those 32.",scale)
    p.text(67,256,"Neighboring gaps in the x coordinate",22,INK,True)
    p.text(67,287,"After sorting the three estimated prime contrasts",17,QUIET)
    pt = lambda a,b:(128+7.36*a,655-5.45*b)
    poly = lambda v:[pt(x,y) for x,y in v]
    h = 1000*L/(C*T)
    c = 2000*B/(C*T)
    large = [(0,0),(2*h,0),(2*h,c),(c,2*h),(0,2*h)]
    p.region(poly(large),"D4EAE4")
    p.region(poly([(0,0),(h,0),(h,h),(0,h)]),"F5DAD0")
    for i in (0,12,24,36,48,60):
        x,y = pt(i,i)
        p.line(x,311,x,655,LINE,1)
        p.line(128,y,592,y,LINE,1)
        p.text(x,681,str(i),17,QUIET,False,.5)
        p.text(105,y+6,str(i),17,QUIET,False,1)
    for v,color in ((large[1:],TEAL),([(h,0),(h,h),(0,h)],RED)):
        for a0,b0 in zip(poly(v),poly(v[1:])):
            p.line(*a0,*b0,color,2,(6,5))
    for i,d in f["details"].items():
        x,y,z = sorted(500*sum(refs[j][0])/T for j in d["triple"])
        color = RED if int(i) in s["buys"] else TEAL if i in a else GREY
        p.dot(*pt(y-x,z-y),7.2 if color==RED else 5.1,PAPER)
        p.dot(*pt(y-x,z-y),5.8 if color==RED else 4,color)
    p.text(359,715,"First gap    /    thousandths",17,QUIET,False,.5)
    p.g.save()
    p.g.translate(49,484)
    p.g.rotate(-pi/2)
    p.text(0,0,"Second gap    /    thousandths",17,QUIET,False,.5)
    p.g.restore()
    p.text(679,256,"Which triples need another reading?",22,INK,True)
    data = [(RED,"4","Triggered on the measured lists",
             "Both estimated gaps were strictly below 0.024.",
             "The two conjugate pairs were predicted in advance."),
            (TEAL,"14","Could trigger under different errors",
             "We constructed admissible reports for all 18 triples",
             "in the two shaded regions, including the four above."),
            (GREY,"14","Could never trigger within the bounds",
             "The full cycle and pairing checks ruled out the rest.",
             "The initial spread test had already excluded 59,104.")]
    for i,(color,n,label,line1,line2) in enumerate(data):
        y = 332+137*i
        p.dot(693,y-7,7,color)
        p.text(771,y,n,27,color,True,1)
        p.text(797,y,label,20,INK,True)
        p.text(797,y+35,line1,18,QUIET)
        p.text(797,y+62,line2,18,QUIET)
    p.text(67,792,"The wave predicted the requests. All four triples still admitted ties after probe 6.",23,INK,True)
    p.text(67,834,"Two of the four actual messages were ambiguous. Both were resolved by asking the x recorder for a rank.",19)
    p.text(67,871,"Numerical Picard candidates. The triples reuse lifts. Shading shows the ideal and worst-case thresholds at the true pilot pairing.",16,QUIET)
    return p.png()


def labels(scale=1.25):
    v = load("screen241.json")["results"]["mixed"]["details"]["4000"]
    obs = columns(rows("mixed"),(7,),False)
    refs = pool("mixed")
    ids = v["triple"]
    bx = sorted(obs[2][i] for i in ids)
    x = sorted(refs[i][0] for i in ids)
    need(all(l<=a<=b<=h for l,h in bx for a,b in x),"Incomplete overlap")
    p = Page("HIDDEN LABELS     /     241",
        "Even perfect wave data can leave the labels lost",
        "Triple 4,000. Each measured x interval contains all three independent wave estimates.",scale)
    p.text(67,260,"What the x recorder measured",22,INK,True)
    p.text(67,296,"Allowed intervals and the three possible clean x values",17,QUIET)
    at = lambda x:155+12500*(x-1.935)
    for i in range(4):
        val = 1.94+i*.01
        u = at(val)
        p.line(u,338,u,623)
        p.text(u,656,f"{val:.2f}",17,QUIET,False,.5)
    for j,(l,h) in enumerate(bx):
        y = 391+j*91
        a,b = at(l/T),at(h/T)
        p.text(136,y+7,"x"+str(j+1),20,INK,True,1)
        p.line(a,y,b,y,"B7D7CF",17)
        for u in (a,b):
            p.line(u,y-13,u,y+13,TEAL,2.8)
    for j,(l,h) in enumerate(x):
        z = at((l+h)/(2*T))
        p.text(z,349,"ABC"[j],16.2,BLUE,True,.5)
        p.line(z,365,z,604,BLUE,1.2,(5,4))
        for y in (391,482,573):
            p.dot(z,y,7.3,PAPER)
            p.dot(z,y,5.6,BLUE)
    p.text(67,706,"A, B and C mark the clean interval midpoints.",17,QUIET)
    p.text(768,260,"Six pairings survive both probes",22,INK,True)
    p.text(768,296,"Within a column all three send the same message.",17,QUIET)
    for i,(color,label,perms) in enumerate(((TEAL,"Even",("ABC","BCA","CAB")),
                                            (RED,"Odd",("ACB","BAC","CBA")))):
        xx = 886+303*i
        p.text(xx,361,label,20,color,True,.5)
        for j,perm in enumerate(perms):
            yy = 425+63*j
            for n,u in enumerate(perm):
                p.dot(xx+(n-1)*56,yy-7,21,"E1EDEA" if not i else "F5E3DA")
                p.text(xx+(n-1)*56,yy,u,20,color,True,.5)
        p.text(xx,619,"3 possibilities",18,QUIET,True,.5)
    p.text(768,677,"Within each column the first letter is unique.",18)
    p.text(768,706,"A three-valued answer restores the link.",18,TEAL,True)
    p.text(67,791,"Which clean packet goes with the lowest x report?",23,INK,True)
    p.text(67,832,"Only the recorder retained that link. More readings of the same states can be identical across all six assignments.",19)
    p.text(67,871,"A, B and C are in increasing clean x order. The code sends pilot rank. No extra x label accompanies a probe.",16,QUIET)
    return p.png()


if __name__=="__main__":
    write = mode()
    save("GAPS241.png",gaps(),write)
    save("LABELS241.png",labels(),write)
