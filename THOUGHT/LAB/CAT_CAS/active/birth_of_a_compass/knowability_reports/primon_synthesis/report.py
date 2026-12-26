"""PRIMON. Typeset the illustrated synthesis and its source manifest.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B report.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthesize existing primon evidence and draw the archived trial
OFF-FRAME: retrospective editorial work with no new study or test
"""
import json, math, hashlib, io, re, os
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader

here=Path(__file__).resolve().parent
labroot=here.parents[4]
A=here.parents[1]/"automorphic_instruments"
sources={}
def read(p):
    b=p.read_bytes()
    sources[str(p.relative_to(labroot))]=hashlib.sha256(b).hexdigest()
    return b
def data(p):
    return json.loads(read(A/(p+".json")))
def check(test):
    if not test:
        raise RuntimeError("Record check failed")
T=json.loads(read(here/"slice.json"))
check(len(T)==327)
occ=data("picard_occupancy/result")
first=data("picard_occupancy/isolation")
check(hashlib.sha256(read(A/"picard_occupancy/trial.json")).hexdigest()==occ["trial_sha256"])
windows={first["center"]:occ["center_distance"]/occ["scale"]}
for folder in ["mixture","unpaired","clock","completion","twist","registration"]:
    v=data("picard_"+folder+"/occupied")["inclusion"]
    windows[v["center"]]=v["distance"]/v["scale"]
centers=data("picard_tail301/centers301")
check(set(windows)==set(centers[:7]))
test=data("picard_tail301/verdict301")["tests"][0]
check(sum(x["robust"] for r in test["cases"] for x in r["witnesses"])==48)
early=data("one_digit/harmonic224")
rows=early["rows"]["clean"]
gap=data("one_digit/gap242")
check(len(rows)==34 and all(abs(r["corrected"])<abs(r["raw"]) for r in rows))
check([gap["bounds"][k]["lower_bound"] for k in ["final","extra"]]==[94,109])
disk=data("picard_joint/disks")
check(sum(bool(q["passed"]) for q in disk)==11)
sw=data("picard_joint/switch")
abl=data("picard_compass/ablation")
codes=data("picard_compass/inferred0")["winners"][0]["codes"]
check([sum(g["by_distinct"].values()) for g in abl]==[144,24])
check(all(x["edges"]==32 for x in data("picard_compass/results")["panels"]))
faces=data("picard_faces/checked")
check(Counter(c["status"] for panel in faces for c in panel if c["active"])==dict(multiple=22,unique=2,unresolved=8))
clock=data("uniform_picard/grade")
rivals=data("uniform_picard/rivals")
extra=data("uniform_picard/extra")
check(len(clock)==20 and sum(len(c["cover"])==1 for c in clock)==15)
def hits(records,i):
    return [c["q"] for c in records if c["row"]==i and c["status"]=="witness" and not c.get("control")]
check(sum(len(hits(rivals,c["row"])) for c in clock)==12)
local=data("local_global/secret")
sg=data("local_global/audit")["groups"]
ix=next(x for x in sg if x["d"]==220559 and x["a"]==210)
forms=sorted([local[i] for i in ix["labels"]])
check(len(forms)==8 and [210,121,280] in forms and [210,191,306] in forms)
banks=data("hidden_euler/extension")
law=data("hidden_euler/rigidity")
bank=next(i for i,a in enumerate(banks) if a["d"]==12451)
mode=data("hidden_euler/basis")[bank]["phase"]
def prime(p):
    return all(p%k for k in range(2,math.isqrt(p)+1))
primes=[p for p in range(2,4097) if prime(p)]
spec=[[r[banks[bank]["rootlinks"][primes.index(p)]]//5 for p in [5,7,11]] for r in mode]
check(len(set(tuple(r[:2]) for r in spec))==9 and len(set(map(tuple,spec)))==13)
grade=data("hidden_euler/checked")
tot=sum((Counter(x["grid"]) for x in grade),Counter())
check(len(grade)==18 and sum(x["n"] for x in grade)==1345 and tot["split"]==4227 and not tot["copy_split"])
pc=data("hidden_euler/product_checks")
check(sum(q["equalities"] for q in pc)==2496 and pc[bank]["equalities"]==36)
fam=data("outside_inventory/evidence")
famq=data("outside_inventory/questions")
fama=data("outside_inventory/replies")
famb=data("outside_inventory/target")
lev=data("outside_inventory/identified")
obs=data("outside_inventory/signal")
cross=data("outside_inventory/crosscheck")
check(fam["odd"]-fam["rank"]==163 and fam["held_correct"]==32 and int(fam["completions"])==2**163)
check(lev["level"]==12451 and len(obs["coefficients"])==4096)
cc=data("spatial_level/committed")
out=data("spatial_level/verdict")
ordered=[out[cc["order"].index(i)] for i in range(len(out))]
aud=data("spatial_level/checked")
check([aud[k] for k in ("announced","fresh","schedule","checked")]==[6,7,11,264])
for j in ["outside_inventory","hidden_euler","picard_joint"]:
    check(data(j+"/kernel")["status"]=="lean_kernel_verified")

W,H=640,850
F=Path("/usr/share/fonts/truetype")
for name,file in {"S":"liberation/LiberationSerif-Regular","I":"liberation/LiberationSerif-Italic","SB":"liberation/LiberationSerif-Bold","R":"dejavu/DejaVuSans","B":"dejavu/DejaVuSans-Bold","M":"dejavu/DejaVuSansMono","MB":"dejavu/DejaVuSansMono-Bold"}.items():
    fm.registerFont(TTFont(name,str(F/(file+".ttf"))))
navy="#102A3B"
black="#102333"
paper="#FAF9F4"
muted="#445F6F"
gray="#647785"
pale="#D9E3E3"
teal="#006E6C"
jade="#74E3C0"
orange="#B14021"
gold="#FFAF71"
violet="#594B9D"
blue="#226496"
light="#E9F3EF"
cream="#F8EDE3"
white="#FFFFFF"
(here/"output/pdf").mkdir(parents=True,exist_ok=True)
C=canvas.Canvas(str(here/"output/pdf/PRIMON.pdf"),pagesize=(W,H),pageCompression=1,invariant=1)
C.setDateFormatter(lambda *args:"D:20261222230000Z")
C.setTitle("PRIMON | The geometry of knowability")
C.setAuthor("Raul R Romero / AGS Lab / Codex synthesis")
C.setSubject("Finite measurements of infinite arithmetic waves. Research synthesis through the spatial-level checkpoint.")
pg=0
log=[]
def col(c):return HexColor(c)
def rect(x,y,w,h,c):
    C.setFillColor(col(c));C.rect(x,H-y-h,w,h,stroke=0,fill=1)
def dot(x,y,r,c,outline=None):
    C.setFillColor(col(c))
    if outline:C.setStrokeColor(col(outline));C.setLineWidth(1)
    C.circle(x,H-y,r,fill=1,stroke=bool(outline))
def ln(x,y,x2,y2,c=pale,w=0.7,dashed=False):
    C.setStrokeColor(col(c));C.setLineWidth(w)
    if dashed:C.setDash([2,2])
    C.line(x,H-y,x2,H-y2)
    if dashed:C.setDash()
def wid(text,font,size):return fm.stringWidth(str(text),font,size)
def txt(x,y,s,f="R",n=10,c=navy,a="l",maxw=None):
    s=str(s)
    if maxw and wid(s,f,n)>maxw:
        n=n*maxw/wid(s,f,n)
    w=wid(s,f,n)
    if a=="r":x-=w
    if a=="c":x-=w/2
    if x<0 or x+w>W+.01:log.append(("margin",pg,s[:32],x,w))
    for cp in set(s):
        if ord(cp)>127 and ord(cp) not in fm.getFont(f).face.charWidths:log.append(("missing glyph",pg,cp,f))
    C.setFillColor(col(c));C.setFont(f,n);C.drawString(x,H-y,s)
def para(x,y,s,w=544,n=12.1,lead=16.2,f="R",c=navy,limit=None):
    for item in s.split("\n"):
        line=""
        for word in item.split():
            nxt=(line+" "+word).strip()
            if wid(nxt,f,n)>w and line:
                txt(x,y,line,f,n,c);line=word;y+=lead
            else:line=nxt
        txt(x,y,line,f,n,c);y+=lead
    if limit and y-lead>limit:log.append(("vertical",pg,s[:30],round(y-lead),limit))
    return y
def tag(x,y,s,c=teal,n=9.2):
    txt(x,y,s.upper(),"MB",n,c)
def jump(x,y,w,h,k):
    C.linkRect("",str(k),(x,H-y-h,x+w,H-y),relative=0,thickness=0)
def url(x,y,w,h,site):
    C.linkURL(site,(x,H-y-h,x+w,H-y),relative=0,thickness=0)
def start(section,title,deck,src="",sz=34):
    global pg
    if pg:C.showPage()
    pg+=1
    rect(0,0,W,H,paper);C.bookmarkPage(str(pg));C.addOutlineEntry(title,str(pg))
    if pg==1:return
    ln(48,52,592,52,navy,1)
    tag(48,38,"PRIMON    /    "+section)
    txt(592,38,"AGS LAB     /     DEC 2026","M",9,muted,"r")
    txt(47,101,title,"S",sz,navy,maxw=546)
    para(48,131,deck,n=12.3,lead=16.9,c=muted,limit=169)
    ln(48,799,592,799,navy,.85)
    txt(48,819,"CONTENTS","MB",8.7,teal);jump(43,804,64,25,2)
    txt(121,819,src,"M",8,muted,maxw=416)
    txt(592,819,f"{pg:02} / 22","MB",9,navy,"r")
def block(y,title,s,end,x=48,w=544):
    txt(x,y,title,"B",13.4,black,maxw=w)
    return para(x,y+23,s,w=w,n=11.2,lead=15.9,limit=end)
def note(y,h,label,body,bg=navy):
    rect(48,y,544,h,bg);tag(64,y+22,label,jade if bg==navy else teal)
    para(64,y+46,body,510,11.2,15.8,c=white if bg==navy else navy,limit=y+h-10)
def eq(y,s,h=49,n=14.3):
    rect(48,y,544,h,light)
    txt(320,y+h/2+5,s,"R",n,teal,"c",516)
def caption(y,s,end=793):
    para(48,y,s,544,9.4,13.0,c=muted,limit=end)
def small(x,y,s,c=muted):
    txt(x,y,s,"R",9.2,c)
def charttitle(y,num,title):
    tag(48,y,"Fig. "+num);txt(108,y,title,"B",11.1,navy,maxw=480)
def table(y,head,rows,widths,rh=30):
    rect(48,y,544,25,navy)
    x=48
    for name,k in zip(head,widths):
        txt(x+9,y+16,name,"B",9,white,maxw=k-15);x+=k
    for i,row in enumerate(rows):
        top=y+25+i*rh
        rect(48,top,544,rh,white if i%2==0 else "#F0F3F1")
        x=48
        for j,(s,k) in enumerate(zip(row,widths)):
            txt(x+9,top+rh*.5+3.5,s,"B" if j==0 else "R",10,navy if j==0 else muted,maxw=k-15)
            x+=k
    ln(48,y+25+len(rows)*rh,592,y+25+len(rows)*rh)
def field():
    n=1440
    w=np.arange(n)/n
    M=np.zeros((31,31))
    for i,j,a in T:M[i,j]=a;M[j,i]=-a
    sin=np.sin(2*math.pi*w[:,None]*np.arange(31)[None,:])
    V=(sin@M@sin.T)[::-1,:].T[:,::-1]
    V=V[::-1,:]/abs(V).max()
    # horizontal u increases to right. Vertical v increases up.
    A=np.clip(abs(V)**.74,0,1)
    base=np.array([11,32,47])
    hi=np.where((V>0)[:,:,None],np.array([99,225,197]),np.array([255,150,97]))
    c=base+(hi-base)*A[:,:,None]
    c+=np.exp(-((np.abs(V)*8-np.rint(abs(V)*8))/.034)**2)[:,:,None]*12*(A[:,:,None]>.1)
    return Image.fromarray(np.clip(c,0,255).astype("uint8"))
start("","PRIMON","")
rect(0,0,W,H,"#0B202F")
img=field()
C.drawImage(ImageReader(img.crop((0,180,1440,1140))),0,H-650,width=640,height=427)
tag(46,51,"AGS LAB   /   BIRTH OF A COMPASS",jade,10)
txt(593,51,"RESEARCH REPORT     12.2026","M",9.5,white,"r")
ln(46,67,593,67,"#466773")
txt(41,155,"PRIMON","B",76,white)
txt(47,202,"The geometry of knowability","S",36,jade)
txt(48,690,"How can a finite observer identify","S",27,white)
txt(48,722,"an infinite arithmetic wave?","S",27,white)
ln(48,749,592,749,"#466773")
txt(48,774,"RA\u00daL R ROMERO     /     AGS RESEARCH","MB",9.6,jade)
txt(48,796,"Synthesis by Codex   \u00b7   Through the spatial-level checkpoint","R",9.5,white)
txt(592,821,"01 / 22","MB",9,white,"r")

start("Overview","How close are we?","The Compass can settle some infinite questions with finite evidence. It still depends on prior knowledge of which mathematical worlds are allowed.","Synthesis   /   Evidence directory on pp. 21-22")
txt(48,201,"4,096","S",48,teal)
txt(187,186,"coefficients agreed exactly.","B",15)
txt(187,207,"More than 10\u2074\u2079 different waves still fit.","R",13,muted)
ln(48,229,592,229)
para(48,257,"One more reading changed the answer. Measured away from the critical line, the original wave\u2019s magnitude fixed its arithmetic scale. With a primitive weight-one promise, the coefficients then identified the entire wave. Relax that promise and an explicit rival can pass again.",n=12,limit=324)
block(362,"What the lab has established","Computer-assisted arguments place genuine odd Picard waves in seven narrow spectral windows. In a separate weight-one system, exact rank calculations count 163 independent signs hidden from every coefficient magnitude. Both results extend beyond finite curve fitting.",453)
block(483,"What remains open","No single blind run here has inferred the field, spectrum, measurement conventions and global reflection law of an unfamiliar automorphic system, then independently certified its predictions. A completion percentage would conceal that gap.",568)
ln(48,591,592,591)
tag(48,612,"Reading guide   /   select a section")
for j,(p,s) in enumerate([(3,"The physical model"),(4,"A test of knowability"),(5,"Vocabulary"),(6,"From error to existence"),(8,"The geometry of phase"),(11,"Arithmetic and rigidity"),(13,"Rivals and the mirror"),(15,"A spatial challenge"),(17,"What the Compass learned"),(18,"Synthesis and next test"),(20,"Mathematical notes"),(21,"Evidence and sources")]):
    x=48+(j//6)*280;y=641+(j%6)*26
    txt(x,y,f"{p:02}","MB",10,teal);txt(x+30,y,s,"R",11.2,navy)
    jump(x,y-15,253,24,p)

start("01   /   Physical motivation","What a prime has to do with a wave","Near a spacelike singularity, a mathematical model of gravity turns the dynamics into motion inside a billiard with symmetry walls. Its quantum states carry arithmetic information.","Theory   /   Hartnoll & Yang [A]   /   De Clerck, Hartnoll & Yang [B]")
charttitle(193,"01","Three descriptions of a state")
for i,(tag1,sub,nm) in enumerate([("Spatial wave","Where it oscillates","\u03c8(x, y)"),("Complex function","How scales interfere","L(s)"),("Prime gas","How local weights enter","a(p)")]):
    x=48+i*187
    rect(x,213,170,105,light if i!=1 else navy)
    txt(x+85,250,nm,"R",21,teal if i!=1 else jade,"c")
    txt(x+85,278,tag1,"B",11.5,navy if i!=1 else white,"c")
    txt(x+85,298,sub,"R",9.1,muted if i!=1 else white,"c")
    if i:txt(x-8,272,"\u2194","R",14,teal,"c")
caption(339,"Diagram of the correspondence. A Mellin transform compares scales. An Euler product encodes local arithmetic where that product converges. Normalization and symmetry determine the precise maps.",376)
block(399,"Why the prime list alone cannot identify the state","For s = \u03c3 + it, each term carries an amplitude and a phase. The prime 5 contributes the same frequency log 5 to every state. The coefficient a(5) tells us how this state uses it.",466)
eq(486,"a(p) p^(\u2212s)  =  a(p) p^(\u2212\u03c3) exp(\u2212it log p)")
block(568,"Where the physics enters","The original primon model links a modular billiard to a scaling wave on the critical line. Its higher-dimensional relative uses hyperbolic three-space and, in the Gaussian case, arithmetic in the complex integers. The lab also uses weight-one theta series as separate tests with exact arithmetic.",663)
note(684,92,"Scope","These are mathematical models motivated by near-singularity physics. No astrophysical black hole was observed. The experiments test how measurements identify a state within specified mathematical rules.")

start("01   /   Measurement","When does a record settle a question?","Two observers can hold equally many readings and know different things. The deciding issue is which alternatives their instruments still allow.","Interpretation   /   The Final Polytope   /   The Geometry of Knowability")
eq(186,"C(y) = { x in W  |  every predicted reading fits its error interval }",56,13.5)
para(48,274,"W is the set of allowed worlds. A record y identifies the answer Q if C(y) is nonempty and Q has the same value for every surviving world. Identification of Q can be easier than reconstructing x.",limit=329)
charttitle(361,"02","Three outcomes for the same question")
for j,(name,desc,types) in enumerate([("Unresolved","Two answers survive.",[1,1,2]),("Identified","All survivors agree.",[1,1,1]),("Inconsistent","No survivor fits.",[])]):
    x=48+185*j
    rect(x,378,174,118,white)
    for i,v in enumerate(types):
        dot(x+54+i*33,411,10,teal if v==1 else orange)
    if not types:txt(x+87,418,"\u2205","R",23,orange,"c")
    txt(x+87,451,name,"B",12,navy,"c")
    txt(x+87,474,desc,"R",9.7,muted,"c")
caption(517,"Schematic. Each dot is a compatible world. Its color gives the answer to the question. An empty set is evidence against the assumptions, the calibration or the record.",552)
block(581,"Three different jobs for the Compass","Recovery estimates a quantity. Identification rules out every alternative answer. Existence proves that at least one world actually satisfies the laws. Study 301 shows why these jobs have to be scored separately.",656)
note(681,97,"The Canon as a working hypothesis","Treat entropy as the boundary. Name the distinctions the instrument erases, count surviving alternatives where possible, then predict what restoring one measurement will reveal. These counts carry no claim about gravitational entropy.")


start("01   /   Reader\u2019s guide","A vocabulary for two kinds of waves","The word level does two jobs in this literature. One use names a place in the spectrum. The other describes the arithmetic symmetry of a wave.","Reading guide   /   [A, B] and the laboratory records [02-11]")
tag(48,198,"Picard waves    /    pages 6-10")
block(229,"Spectral parameter r","Think of a standing wave constrained by walls. Only certain oscillation rates fit. On the three-dimensional hyperbolic domain here, a spectral parameter r corresponds to Laplace eigenvalue 1 + r\u00b2. A window is a short interval where the lab looks for such a rate. Odd waves change sign under a specified reflection.",328)
block(357,"Norm and orientation","A Gaussian integer a + bi has norm a\u00b2 + b\u00b2. The factors 2 + i and 2 \u2212 i both have norm 5. They carry opposite angles. Counting only the norm merges them. An angular channel weights them by phase, so exchanging the two directions can change what the instrument sees.",444)
ln(48,460,592,460)
tag(48,486,"Weight-one forms    /    pages 11-17")
block(519,"Level H and character \u03c7","A modular form follows transformation rules under integer matrices. The level specifies a congruence condition on those matrices. The character supplies a phase. Weight one specifies how a further scale factor enters the transformation. H = 12451 is an integer in that rule, unrelated to the spectral parameter near 64.",616)
block(642,"Modes, prime weights and primitive waves","A mode responds to each commuting arithmetic operation by a number, its eigenvalue. With the usual normalization the prime eigenvalues appear as Fourier coefficients a(p). A primitive newform first appears at its own level. At larger levels, copies of a lower-level wave at different scales can enter a mixture.",746)
caption(775,"The Compass is the lab\u2019s measurement and inference procedure. Its available observations change from test to test.")

start("02   /   Instruments","The error hiding beside prime 127","On a finite observation grid, the seventh harmonic of prime 2 can interfere with the reading at 127. Its strength is already constrained by the fundamental at 2.","[01] harmonic224.json   /   PEEL227.md   /   GAP242.md")
charttitle(186,"03","Absolute error at 127 across 34 simulated finite products")
x0=115;x1=565;y0=237;y1=384
def errY(e):
    return y1-(math.log10(max(abs(e),1e-8))+8)/6*(y1-y0)
for v,lab in [(-2,"0.01"),(-4,"10\u207b\u2074"),(-6,"10\u207b\u2076"),(-8,"10\u207b\u2078")]:
    y=errY(10.**v);ln(x0,y,x1,y);txt(x0-10,y+3,lab,"M",9,muted,"r")
for j,r in enumerate(rows):
    x=x0+j*(x1-x0)/33
    a,b=errY(r["raw"]),errY(r["corrected"])
    ln(x,a,x,b,"#A8C5C2",1.5);dot(x,a,3,orange);dot(x,b,3,teal)
    if j in [0,10,20,33]:txt(x,401,j,"M",8.8,gray,"c")
for x,c,s in [(115,orange,"Before subtraction"),(276,teal,"After subtracting the 128 harmonic")]:
    dot(x,209,3.5,c);small(x+9,212,s)
caption(425,"The vertical scale is logarithmic. Each pair is one stored packet, in archive order. All 34 errors fell. The worst dropped from 0.002928 to 0.00003635, a factor of 80.6. This example was selected after seeing the peak.",473)
block(502,"Why it works","The frequencies differ by log(128/127), about 0.00784. In a quadratic Euler factor the overtones follow from the two local roots. Estimating the weight at 2 therefore predicts the interference at 128 without buying another sample.",586)
block(615,"What happened on a harder check","The preregistered four-prime subtraction on seven reconstructed Maass waves reduced the largest error at 127 from 0.00286380 to 0.00000818. The number of estimates within 0.03 stayed at 266 out of 266. The estimates became more precise.",704)
caption(743,"A separate cost result on 76 archived Picard levels also depended on the question. The final island map cost 94 readings. Certifying every intermediate map in spectral order cost 109. These are archive-specific minima.")

start("02   /   Spectral evidence","Does a mathematical wave exist?","Excluding every wrong orientation can still leave an empty interval. The lab needed a second argument to put a genuine eigenvalue inside each candidate window.","[02] Study 301   /   [03] Picard inclusion, isolation and registration")
charttitle(186,"04","Certified distance from seven candidate centers")
xx=215;dx=335
for u in range(0,11,2):
    x=xx+dx*u/10
    ln(x,227,x,412,pale);txt(x,218,u,"M",9,gray,"c")
for i,(v,b) in enumerate(sorted(windows.items())):
    y=242+i*25.7
    txt(49,y+4,f"{float(v):.10f}","M",10.4,navy)
    ln(xx,y,xx+dx*b*1e10,y,teal,4)
    dot(xx+dx*b*1e10,y,3.7,teal)
    txt(xx+dx*b*1e10+9,y+3,f"{b*1e11:.2f}","M",9.3,teal)
ln(xx+dx,225,xx+dx,413,orange,1.6,True)
tag(49,217,"Center r",muted,8)
caption(439,"Upper bounds on |r \u2212 center| in units of 10\u207b\u00b9\u00b9. The orange line marks the chosen half-width of 10\u207b\u00b9\u2070. Each bar concerns an odd-sector wave. Bar lengths represent bounds on the possible offsets.",473)
block(507,"First came exclusion","Study 301 allowed every unmeasured Fourier mode to help the rival. It excluded 48 of 48 relative reversals at 16 locations, conditional on a nonzero qualifying wave. At the closest sign call, the ratio A\u2083\u2082/A\u2082\u2081 still lay between \u22120.003778 and \u22120.003775.",601)
block(625,"Then came inclusion","At r near 64.45547594, a 327-mode trial met the vertical walls exactly. Bounding its remaining wall error and spectral residual placed an eigenvalue nearby. A separate isolation argument established uniqueness in that odd chamber. Six more centers later received certificates.",721)
caption(755,"Seven certificates are documented here. The remaining nine centers have no such certificate in this set. That is a statement about coverage, with no inference that the other windows are empty.")

start("03   /   Phase","A blind spot in every fixed view","On the occupied Picard branch near r = 64.6422484, two angular contrasts preserve an orientation distinction together. Every fixed linear projection loses it somewhere.","[04] picard_joint   /   LAW.md, DISKS.md and SWITCH.md")
eq(181,"Z\u2095(w) = log G\u2095(w) \u2212 log G\u208b\u2095(w)          h = 4 or 8",48)
para(48,255,"G is the angular prime gas at w = \u03c3 + iT. Reversing the orientation changes the sign of both contrasts. Over \u03c3 \u2265 4.5, the lab\u2019s argument excludes a simultaneous zero. Yet every nonzero fixed complex linear combination has infinitely many zeros in this region.",n=11.6,lead=15.7,limit=319)
charttitle(344,"05","Numerical witnesses for the fixed projections")
labels=[("4","Order 4 alone"),("8","Order 8 alone"),("complex","Orders 4 and 8 with weights 1 and i"),("kill5","Cancel the fundamental at norm 5")]
for j,(k,s) in enumerate(labels):
    y=376+j*27
    txt(49,y+3,s,"R",10.5)
    ds=[d for d in disk if d["name"]==k]
    for i,o in enumerate(ds):
        x=395+i*35
        dot(x,y,7,teal if o["passed"] else paper,None if o["passed"] else orange)
    txt(582,y+3,f"{sum(d['passed'] for d in ds)} / 4","MB",10,navy,"r")
caption(489,"Filled dots mark certified zero disks of radius 0.02. Five open dots remain inconclusive. The lab\u2019s winding argument covers all fixed projections. These 16 targeted attempts are illustrations.",535)
block(558,"A switch based on one known coordinate","Use (Z\u2088 \u2212 c Z\u2084)/(1+|c|). Choose c = 322/289 for \u03c3 up to 9.17453 approximately and \u2212238/169 above the switch. The first projection cancels the fundamental at norm 17. The second cancels it at 13.",646)
note(666,110,"What survived across four occupied windows","The chosen output stays above 0.001 \u00d7 5^(\u2212\u03c3/2) in magnitude. This is a positive margin that shrinks as \u03c3 grows. The selector is cheap because \u03c3 is public. It still needs both angular inputs, and a reference to name an absolute orientation.")

start("03   /   Phase","Where the tesseract came from","The Compass recovered four commuting switches from scrambled observations. Looking closely at what the experiment supplied tells us what the cube means.","[05] picard_compass   /   [06] picard_faces")
charttitle(190,"06","One recovered panel, with the anonymous site numbers restored")
rect(48,207,273,230,navy)
coords=[]
for v in codes:
    a,b,c,d=[1 if (v>>j)&1 else -1 for j in range(4)]
    coords.append((184+(1+.41*d)*(66*a+14*c),321+(1+.41*d)*(52*b-15*c)))
for i,v in enumerate(codes):
    for bit in range(4):
        j=codes.index(v^(1<<bit))
        if j>i:ln(*coords[i],*coords[j],gold if bit==3 else "#7198A6",1.25)
for i,(x,y) in enumerate(coords):
    dot(x,y,9,jade if codes[i]&8 else white);txt(x,y+3,i,"MB",8.5,navy,"c")
for k,(a,b) in enumerate([("16","sites in each panel"),("32 / 32","edges recovered twice"),("144 \u2192 1","matching sets at center 0"),("24 \u2192 1","matching sets at center 3/8")]):
    y=234+54*k
    txt(344,y,a,"SB",22,teal);txt(344,y+16,b,"R",10.3,muted)
caption(461,"Orange edges flip the fourth coordinate. Each panel used one intact wave and eight channels, each deleting one ideal and its multiples. The two panels share a single parent spectrum.",505)
block(528,"What the Compass had to infer","Each channel retained the same site identities, but names and order were hidden. Each proposed exchange pairs sites whose measured directions agree. Requiring independent exchanges to commute left one matching set per panel. Scrambling the registration defeated all 32 controls per panel.",616)
block(646,"How far the geometry reaches","The experimenter built the sampling grid from four prime periods. The cube is a recovered property of that instrument. In a separate test of which direction was deleted, the original spatial uncertainties allowed only 2 unique answers in 32 targeted cases. The other 30 split into 22 with several possibilities and 8 unresolved.",759)
caption(777,"The distinction matters. Recovering the shape of a measurement grid does not identify everything placed on it.")

start("03   /   Phase","What the instrument knew in advance","Replacing the designed cube with 16 equally spaced observations removed the prime-period hints. The reader knew a quadratic response law and the search range 2 through 64.","[07] uniform_picard   /   grade.json, rivals.json and extra.json")
charttitle(187,"07","A fixed clock on two occupied Picard windows")
for x,title in [(50,"Hidden norm"),(212,"Window 1"),(395,"Window 7")]:tag(x,218,title,muted)
for j,q in enumerate([5,13,17,29,37]):
    y=242+j*26
    txt(56,y+4,q,"MB",11)
    for i,grp in enumerate([0,6]):
        for d in [0,1]:
            row=next(u for u in clock if u["q"]==q and u["group"]==grp and u["orientation"]==d)
            x=207+i*184+d*76
            unique=len(row["cover"])==1
            rect(x,y-10,69,21,teal if unique else cream)
            txt(x+34.5,y+4,"unique" if unique else "tied","B",9,white if unique else orange,"c")
caption(383,"Each pair represents the two orientations. The original test settled 10 of 10 in one window and 5 of 10 in the other. Two windows generated all twenty records.",421)
block(448,"Why a compatible answer can be misleading","All 20 true candidates agreed with three further spatial readings. So did 42 of 52 false alternatives under the direct interval comparison. The stronger question is whether one shared set of coefficients fits every observation simultaneously.",540)
table(554,["True norm / row","Other joint fits at 16 sites","Other fits at 19 sites"],[[str(n)+"   /   "+str(i),", ".join(map(str,hits(rivals,i))),", ".join(map(str,hits(extra,i)))] for n,i in [(29,6),(37,10),(37,7)]],[130,213,201],25)
caption(675,"Post-score joint checks settled two more rows. These three retained explicit rivals under the allowed local model. In row 6, even the prime 31 fit the first 16 observations.",714)
para(48,742,"The supplied rule \u201codd sum of two squares\u201d removes all twelve 16-site rivals. That is arithmetic knowledge the Compass would have to earn in an unfamiliar system.",n=11.2,lead=15.5,limit=783)

start("04   /   Rigidity","Two lattices with the same local story","Imagine receiving every modular view of a lattice, with no coordinates kept in common. Some globally different lattices still look identical. One spatial question can separate them.","[08] local_global   /   LAW.md and audit.json")
eq(184,"Q\u2081 = 210x\u00b2 + 121xy + 280y\u00b2        Q\u2082 = 210x\u00b2 + 191xy + 306y\u00b2",53,13.5)
para(48,265,"Both have discriminant \u2212220559 and shortest squared length 210. Neither represents any of the 564 primes through 4096. At each modulus, a change of coordinates can align the forms. One integral change of basis cannot do that globally.",n=11.6,limit=330)
charttitle(362,"08","At which squared length does a second direction appear?")
for i,(a,b,c) in enumerate(forms):
    y=394+23*i
    color=orange if b in [121,191] else teal
    txt(55,y+3,"b = "+str(b),"MB",9.4,color)
    x=145+(c-250)*6.4
    ln(145,y,x,y,color,2 if color==orange else 1);dot(x,y,4,color)
    txt(x+10,y+3,c,"M",9.8,color)
x=145+30*6.4
ln(x,380,x,571,orange,.9,True)
caption(592,"Eight reduced forms with a = 210 and the same discriminant. The mixed coefficient b determines a different second minimum c. At cutoff 280 the first highlighted form has two directions, the other has one.",637)
note(653,121,"A second origin for a cube","The four prime divisors of 210 each give a binary sign choice. Global reflection identifies opposite assignments, leaving eight forms. Three adaptive yes-or-no cutoffs suffice. Seven fixed cutoffs are necessary because each threshold makes just one cut in this ordered list.")

start("04   /   Rigidity","Reaching every place is not enough","At discriminant \u221212451 the moves at 5 and 7 reach all thirteen lattice addresses. Four pairs of waves still give identical readings. A move at 11 separates them.","[09] hidden_euler   /   basis.json, extension.json and rigidity.json")
charttitle(189,"09","Which modes agree when the reader sees only 5 and 7?")
rect(48,207,284,227,white)
for aa in range(3):
    x=117+79*aa
    txt(x,419,aa,"MB",9,navy,"c")
    for bb in range(3):
        y=370-bb*61
        if aa==0:txt(63,y+4,bb,"MB",9,muted)
        g=[(j,c) for j,(a,b,c) in enumerate(spec) if (aa,bb)==(a,b)]
        rect(x-37,y-27,74,54,cream if len(g)>1 else light)
        for h,(j,c) in enumerate(g):
            u=x+(h-(len(g)-1)/2)*32
            dot(u,y,13,[teal,orange,violet][c]);txt(u,y+3.4,j,"MB",9,white,"c")
tag(351,227,"Reading the grid")
para(351,252,"Columns show the folded phase at 5 and rows the phase at 7. Each disk names a wave. A shared cell means a tie.",238,10.8,15,limit=317)
txt(351,334,"Phase at 11","B",10.5)
for i,c in enumerate([teal,orange,violet]):
    dot(361+71*i,357,7,c);txt(373+71*i,361,i,"MB",10)
para(351,391,"Modes 1 and 3 agree at 5 and 7. At 11 their weights are about 0.618 and 2.",237,10.5,14.6,limit=433)
caption(459,"For this field the phase labels are fifths of a turn, with opposite signs identified. A label k gives the weight 2 cos(2\u03c0k/5). Four double cells and five single cells make nine signatures.",506)
block(533,"The general distinction","For a finite abelian group of odd order observed up to inversion, reaching all addresses requires that the measured moves generate the group. Separating every wave requires more. No two proper subgroups together may cover all the moves.",621)
block(651,"What a new prime contributes","One wave can agree with another along one set of directions and with its reflection along the rest. Prime powers replay the same local phase. A direction that mixes the two sets tests whether those choices of sign are globally consistent.",742)
caption(774,"Under a uniform prior, 8 of 13 modes retain one bit of ambiguity. Average uncertainty falls from 8/13 bit to zero.")

start("05   /   Counterexample","The 163 signs the prefix missed","For the wave at discriminant \u221212451, a long run of exact agreement concealed more ambiguity than the original list of thirteen waves could express.","[09] hidden_euler   /   [10] outside_inventory   /   evidence.json and replies.json")
block(191,"Thirty-six tests work inside a specified space","Assume a normalized mixture of the thirteen modes. At primes 5, 7 and 11, twelve coprime product checks apiece force a single pure mode. The largest index needed is 3,115. Inside this space the infinite Euler product follows. The proof is on page 20.",281)
block(309,"A larger space defeats every one of those tests","The lab constructed primitive weight-one waves that agree with mode 1 through index 4,096. The construction uses 602 auxiliary primes. Reversing selected character phases gives 464 binary choices. The prefix imposes 301 independent constraints on these choices.",398)
eq(418,"464 \u2212 301 = 163 free signs          2\u00b9\u2076\u00b3 \u2248 1.17 \u00d7 10\u2074\u2079 rivals")
charttitle(503,"10","One hidden wave compared with its calibrated reference")
asked=[a!=b for a,b in fama["asked"]]
held=[a!=b for a,b in zip(fama["baseline"],famb["answers"])]
check((len(asked),sum(asked),len(held),sum(held))==(163,89,32,14))
for i,arr in enumerate([asked,held]):
    txt(48,530+48*i,["163 asked","32 held out"][i],"B",10)
    for j,flip in enumerate(arr):
        rect(142+(j%55)*8.15,519+48*i+(j//55)*10,6.5,8,orange if flip else teal)
    if i:txt(589,577,"32 / 32 predicted","B",10,teal,"r")
caption(606,"Teal matches the reference. Rust marks a changed sign. Copying the reference gets 18 of 32 held readings. The Compass selected independent primes using a known sign model and 195 reference evaluations.",642)
note(665,111,"Which question costs 163 bits?","Identifying a member of this constructed family takes exactly 163 binary sign questions in the worst case. All rivals share a 4,416-digit level and every coefficient magnitude with one another. Their level differs from the original. Detecting that difference is a separate question.")

start("05   /   Counterexample","One reading across the mirror","The source promises a normalized primitive holomorphic cusp form of weight one. The reader knows 4,096 coefficients. Its level H is hidden.","[10] outside_inventory   /   mirror_source.py, identified.json and LAW.md   /   [C, E, F]")
block(191,"Use two points related by reflection","At s = 3.5 + 1.25i the known coefficients give |L(s)| near 0.996623. The omitted tail is at most 2/(3 \u00d7 4096^(3/2)), about 0.00000255. Across the mirror, at w = 1 \u2212 conjugate(s), the source supplies |L(w)| = 1,687,882,328 to within 0.01%.",279)
eq(297,"H\u00b3 = (4\u03c0\u00b2)\u00b3 |L(w)| / (g |L(s)|)     g = |\u0393(s)/\u0393(w)| = 29 \u00d7 61 \u00d7 125 / 4096")
charttitle(379,"11","The inferred interval contains a single integer level")
X=lambda h:320+207*(h-12451)
lo,hi=lev["level_range_display"]
ln(67,454,573,454,gray)
rect(X(lo),444,X(hi)-X(lo),20,teal)
for u in [12450,12451,12452]:
    x=X(u);ln(x,435,x,469,navy,1.1)
    txt(x,487,f"{u:,}","MB",10.5,navy,"c")
for u in [lo,hi]:
    x=X(u);ln(x,420,x,444,teal,1.2)
    txt(x,411,f"{u:,.3f}","MB",10,teal,"c")
caption(513,"The reflection formula contributes the power H\u00b3 because Re(s) \u2212 1/2 = 3. On the critical line that exponent becomes zero. This particular ratio then loses its scale information.",547)
block(576,"From one integer to the entire wave","At 2 and 3, the coefficients give \u03c7(p) = a(p)\u00b2 \u2212 a(p\u00b2) = \u22121. The residue 3 generates every unit modulo 12451, fixing the character. At this level and character the Sturm bound requires only 1,037 coefficients. Agreement through 4,096 proves equality everywhere.",661)
note(687,91,"Charge the extra information","The emitter used its own scale to integrate the spatial theta series. The extra magnitude is a new measurement. Deriving it from the supplied coefficients alone would contradict the rivals on page 13.")

start("05   /   Counterexample","A rival that survives the mirror","A primitive wave has no inherited dilation filter. Allow copies of the original wave f at other scales, called oldforms, and the same reading can fail exactly.","[10] outside_inventory   /   [11] spatial_level   /   committed.json and checked.json")
block(192,"Build the rival at prime p = 4099","Take X = p^(\u2212s) and z\u2080 = p^(\u2212w) with w = \u22122.5 + 1.25i. Multiply the original L-function by the polynomial below. Each power of X adds a scaled copy f(p\u1d4fz) to the spatial wave.",265)
eq(282,"P(X) = 1 + X (X \u2212 z\u2080) (X \u2212 conjugate(z\u2080)) / p\u2075")
para(48,358,"At w the extra term vanishes. The first change appears at p, where the coefficient increases by |z\u2080|\u00b2 / p\u2075 = 1. The rival passes both old tests while predicting a different arithmetic future.",n=11.3,lead=15.6,limit=396)
charttitle(431,"12","Committed rivals rejected, out of eleven")
for i,(name,num,cost) in enumerate([("Prefix and mirror",0,"prior data"),("Announced points",aud["announced"],"3 readings"),("Fresh points",aud["fresh"],"3 readings"),("Fresh plus scales",aud["schedule"],"19 readings")]):
    y=451+i*29
    txt(48,y+11,name,"B",10)
    for j in range(11):rect(190+j*23,y,20,14,teal if j<num else pale)
    txt(461,y+11,num,"MB",11,navy,"r")
    txt(589,y+11,cost,"R",10,muted,"r")
caption(583,"The panel contained ten isolated changes and a mixture of seven changes. All four protocols retained the original. The 19 readings include the fresh triple. Three separate announced controls bring the audit to 22 per wave.",623)
block(654,"Why the order of the experiment matters","Seven real weights can cancel three announced complex readings, which impose at most six real constraints. After the mixture was fixed, the lab changed a height parameter from 1.95 to 1.9494851. One discrepancy rose to 8.47 \u00d7 10\u207b\u2076, far above the 10\u207b\u00b9\u2074 error budget per reading. A distant isolated change was still invisible.",764)

start("05   /   Spatial evidence","How far can a fixed instrument see?","A unit change at a very large prime barely moves the wave at a fixed height. Matching the observation scale to that prime brings the change within reach.","[11] spatial_level   /   verdict.json, checked.json and LAW.md")
charttitle(187,"13","Size of the spatial symmetry defect as the scale doubles")
tag(48,218,"Prime p");txt(374,211,"Scale index j     /     H = 12451 \u00d7 2\u02b2","B",10,navy,"c")
colors=["#DBE4E5","#93CCD0","#348D93","#05585A"]
for j in range(9):txt(178+48*j,234,j,"MB",9.5,muted,"c")
for i,p in enumerate(cc["single"]):
    y=243+23*i
    txt(134,y+14,f"{p:,}","M",10.2,navy,"r")
    for j,g in enumerate(ordered[i+1]["fresh"]):
        x=156+j*48
        v=g["gap"][0]
        c=colors[sum(v>th for th in [4e-14,1e-6,.01])]
        rect(x,y,44,20,c)
        if j==max(0,math.floor(math.log2(p/12451))):
            dot(x+22,y+10,3.2,gold)
            check(v>=.0204)
for j,(color,desc) in enumerate(zip(colors,["\u2264 4 \u00d7 10\u207b\u00b9\u2074","to 10\u207b\u2076","to 0.01","above 0.01"])):
    x=49+114*j;rect(x,488,15,10,color);txt(x+21,497,desc,"R",9,navy)
dot(502,493,3.4,gold,navy);txt(512,497,"matched","R",9,navy)
caption(526,"Each cell compares g(z) with g(z/(Hz+1))/(Hz+1) at z = (\u22121+it)/H. Pale cells fall inside the rejection margin. Dots mark the scale used in the proof. Earlier scales can already succeed.",566)
block(594,"An example at p = 3,187,469","At the initial scale the defect was about 4.84 \u00d7 10\u207b\u00b2\u2079. The fifth doubling exposed it. At matched scales the smallest defect over all ten rows was 0.020403. An analytic estimate guarantees more than 0.0003 for this isolated unit-change family.",674)
note(691,89,"The unresolved limit","For any fixed finite list of positive heights, the change tends to zero as p grows. A finite precision guarantee needs a restriction on hidden scales. Several changes can also cancel, so the isolated bound alone cannot cover mixtures.")

start("06   /   Synthesis","What did the Compass learn?","The strongest transfer test in the archive recovered the modes of 18 systems from anonymous spatial data. What did the reader have to know first?","[09] hidden_euler   /   REPORT.md and checked.json   /   Interpretation")
charttitle(195,"14","All 9,289 withheld spatial rows at primes 101 through 131")
for i,(name,x) in enumerate([("Compass",48),("Copy one row",48)]):
    y=216+i*42
    txt(x,y+16,name,"B",10.5)
    mid=164+425*tot["copy"]/tot["held"]
    rect(164,y,mid-164,25,pale);rect(mid,y,589-mid,25,teal if i==0 else orange)
    txt((mid+164)/2,y+16,"5,062 empty rows","B",9.8,navy,"c")
    txt((mid+589)/2,y+16,"4,227 "+("correct" if i==0 else "missed"),"B",9.8,white,"c")
caption(311,"At each new prime the reader saw one row from a known nonprincipal address. The achievement was predicting the other addresses. The empty cases require no knowledge of the underlying geometry.",350)
block(375,"What was supplied","The source provided complete, consistently aligned sets of lattice addresses and a model of translations with opposite directions paired. The first pass used 33,625 rows without field or prime names. The extension restored prime labels and added 9,702 rows. Three field choices followed the initial reader freeze.",470)
block(494,"What followed","The reader found a discrete phase basis across 1,345 modes. Scrambling one moving action broke commutation in all 18 systems. With the quadratic recurrence supplied, 5,509,120 predicted coefficients agreed with direct counts. These share one mechanism and cannot be counted as millions of independent discoveries.",590)
block(620,"What remains borrowed","Two integral evaluations at 1/2 + 1.25i agreed within 5.19 \u00d7 10\u207b\u00b9\u2078 for all 1,345 modes. Both used the same Poisson reflection law. The computation tested continuation under that law. An observer facing unfamiliar waves still has to justify using it.",704)
ln(48,728,592,728)
txt(48,761,"Which law made the data legible, and how did the observer learn it?","I",18,teal,maxw=537)


start("06   /   Interpretation","What survives a change of instrument?","The same arithmetic wave can appear as a list of numbers, a pattern in space or an analytic function. The central question is which distinctions survive the passage from one view to another.","Synthesis   /   The Geometry of Knowability   /   The Final Polytope")
tag(48,193,"A common test for three very different failures")
eq(211,"Separation = |reading from x \u2212 reading from y| / (2 \u00d7 error radius)",51,12.8)
para(48,292,"For a single complex reading with equal closed error disks, a value above one rules out a shared reply. At or below one, the midpoint fits both. An exact distinction can be invisible at working precision. For several readings the same rival has to fit them all.",n=11.4,lead=15.8,limit=350)
table(372,["What is hidden","Why the reading fails","What changes the answer"],[
["Orientation  /  p. 8","A fixed projection can vanish.","Retain both angular contrasts."],
["163 signs  /  p. 13","Magnitudes erase every sign.","Ask independent signed questions."],
["Remote change  /  p. 16","The effect falls below error.","Measure at a matching scale."]],[138,187,219],33)
block(537,"The deeper invariant","Group worlds together whenever their exact records agree. A new vocabulary for the same record leaves each group intact. Harmonic subtraction can recover information a decoder ignored. A genuinely new measurement can split a group that no decoder could separate before. At finite precision, overlaps can form chains, so keep the full set of compatible worlds.",654)
note(675,106,"Generative Platonism as a research hypothesis","Call the set of all globally compatible completions the final polytope. Its geometry need not be a literal polytope. The testable prediction is that independent observers should recover the same constraints and successfully predict each other\u2019s withheld readings.")

start("06   /   Outlook","The next test should hide the rules","The decisive advance would be to earn an assumption the current proofs require. Start with a narrow field distinction, then test whether it predicts something outside its training view.","Proposed design only   /   No new run, spectral band or optimization")
tag(48,194,"Worked design   /   two candidate arithmetic systems")
table(211,["Field and norm","Prime 5","Prime 7"],[["Gaussian     x\u00b2 + y\u00b2","2\u00b2 + 1\u00b2 = 5","Impossible mod 4"],["Eisenstein     x\u00b2 \u2212 xy + y\u00b2","Impossible mod 3","3\u00b2 \u2212 3 \u00d7 1 + 1\u00b2 = 7"]],[207,161,176],33)
caption(327,"The Gaussian norm misses residue 3 modulo 4. The Eisenstein norm reduces to (x + y)\u00b2 modulo 3 and misses residue 2. Both rings therefore make concrete, opposite predictions.",366)
block(395,"1    Separate the law from the source","Have an independent source seal the true field, spatial basis, normalization and scale. Offer the observer anonymous spatial correspondence counts on a declared range excluding 5 and 7. Hide labels, ordering clues and file metadata. Charge the full cost of obtaining counts.",482)
block(509,"2    Ask for a prediction before showing the split","Commit to the measurements at 5 and 7, an uncertainty interval and the conditions that would force abstention. Score the existence of norm shells directly. A zero wave amplitude alone can also mean cancellation. Compare with a simple residue classifier on the same input.",597)
block(625,"3    Make a wrong assumption expensive","Break the alignment in a matched control and withhold part of a second inventory. Require the reader to flag unsupported conclusions. On intact data, predict a further complex value for an independent evaluator and name any supplied reflection law.",707)
caption(741,"Passing would establish a two-family distinction. For a stronger discovery claim, repeat with a third family outside the reader\u2019s menu and require a valid refusal or a new predictive law. This proposal remains unrun.",785)

start("Appendix   /   Technical notes","Why finite tests can reach infinity","The proofs use two different routes. In the first, a finite matrix controls a known space. In the second, exact spatial symmetries establish which space a wave belongs to.","[09] hidden_euler/LAW.md   /   [11] spatial_level/LAW.md   /   [C, D]")
block(195,"A    How 36 multiplication checks force purity","Write a(n) as a complex linear combination of the thirteen normalized modes b\u2c7c(n), with weights c\u2c7c and a(1) = 1. Each mode is multiplicative at coprime indices. For p not dividing n, the discrepancy becomes",278)
eq(294,"a(pn) \u2212 a(p)a(n) = \u03a3\u2c7c c\u2c7c [b\u2c7c(p) \u2212 a(p)] b\u2c7c(n)",46)
para(48,365,"At each of 5, 7 and 11, choose 12 test rows n. Adding the automatic row n = 1 gives an invertible 13 \u00d7 13 matrix in the archived basis. A zero discrepancy vector forces b\u2c7c(p) = a(p) for every contributing mode. The three readings distinguish the modes, so exactly one can remain. Ideal factorization then supplies its full Euler product.",n=11.1,lead=15.5,limit=445)
block(471,"B    How a spatial identity constrains the level","Put D = 12451. A weight-one transformation by B sends g(z) to g(Bz)/(cz + d), using the bottom row (c,d). The original is unchanged by U and changes sign under A.",536)
eq(551,"U = [[1, 0], [D, 1]]             A = [[8301, 2], [D, 3]]",42,13.1)
para(48,618,"Suppose g has some finite congruence level M. If both identities hold everywhere, translation and U generate the required image of \u0393\u2081(D) modulo M by elementary shears. The lower-right entry 3 of A generates the units modulo D, fixing the character. Sturm then applies. This argument needs the congruence promise.",n=11.1,lead=15.5,limit=690)
caption(720,"For a fixed false candidate, a nonzero defect has at most M\u00b3/12 zeros on the designated path by a valence bound. An independent uniform 1,536-bit draw has false-pass probability at most M\u00b3/(12 \u00d7 2\u00b9\u2075\u00b3\u2076) with exact comparisons. This zero count gives no lower bound on how large a nonzero defect will be.",790)

start("Appendix   /   Lab evidence","Where to check the claims","Each numbered entry points to a record under the Lab directory below. The report builder records the digest of each input it reads in sources.json. Page numbers link back to the discussion.","Evidence directory   /   Relative paths under the assigned AGS Lab")
txt(48,183,"CAT_CAS/active/birth_of_a_compass/automorphic_instruments/","MB",9.3,teal)
entries=[
(5,"Interference and sampling","one_digit/PEEL227.md",["one_digit/GAP242.md"]),
(6,"Excluding wrong orientations","picard_tail301/STUDY301.md",[]),
(6,"Inclusion and isolation","picard_occupancy/OCCUPANCY.md",["picard_registration/REPORT.md"]),
(7,"Angular blind spots","picard_joint/LAW.md",["picard_joint/DISKS.md","picard_joint/SWITCH.md"]),
(8,"The recovered cube","picard_compass/REPORT.md",[]),
(8,"Missing directions","picard_faces/REPORT.md",[]),
(9,"Clock and rival fits","uniform_picard/REPORT.md",[]),
(10,"Local and global lattices","local_global/REPORT.md",["local_global/LAW.md"]),
(11,"Modes and rigidity","hidden_euler/REPORT.md",["hidden_euler/LAW.md"]),
(12,"Signs and level inference","outside_inventory/REPORT.md",["outside_inventory/LAW.md"]),
(14,"Spatial challenges","spatial_level/REPORT.md",["spatial_level/LAW.md"])]
for i,(p,t,path,other) in enumerate(entries):
    p+=1
    y=203+39*i
    if i%2==0:rect(48,y,544,39,white)
    txt(56,y+23,f"{i+1:02}","MB",10,teal)
    txt(85,y+23,t,"B",9.9,navy,maxw=176)
    txt(271,y+23,path,"M",9.3,muted,maxw=258)
    txt(581,y+23,f"p. {p:02}","MB",9.1,teal,"r");jump(48,y,544,39,p)
    for file in [path]+other:read(A/file)
ln(48,637,592,637)
block(665,"How to audit the report","Start with the record above, then open its linked proof, plan and machine-readable outcomes. The report builder checks selected counts, reconstructs figures and records SHA-256 hashes. The archive contains its own replay scripts. This edition did not rerun the underlying studies.",753)
caption(773,"A digest identifies the bytes used here. It provides no independent timestamp or guarantee against information leakage.")

start("Appendix   /   Sources","Sources and scope","These external references give the physical motivation and the mathematical tools. The numerical outcomes and counterexamples in this report come from the lab records on page 21.","End of report   /   PRIMON remains paused at the spatial-level checkpoint")
refs=[
("A","Hartnoll & Yang","The conformal primon gas and the modular billiard","https://arxiv.org/abs/2502.02661"),
("B","De Clerck, Hartnoll & Yang","Higher-dimensional billiards and automorphic states","https://arxiv.org/abs/2507.08788"),
("C","LMFDB","Sturm bound for classical modular forms","https://www.lmfdb.org/knowledge/show/cmf.sturm_bound"),
("D","H. Bachmann","Modular forms lecture notes, valence formula","https://www.henrikbachmann.com/uploads/7/7/6/3/77634444/mf_2023_lecturenotes_v8.pdf#page=18"),
("E","H. Lee","Hecke characters and theta series","https://www.math.mcgill.ca/~darmon/theses/lee/hao-lee-thesis.pdf#page=23"),
("F","J. Booher","Newforms and the functional equation","https://www.math.canterbury.ac.nz/~f.voloch/Pdfs/nzmri_booher.pdf#page=41")]
tag(48,192,"Select a row to open its external source")
for i,(k,author,label,site) in enumerate(refs):
    y=207+i*37
    ln(48,y,592,y)
    txt(48,y+23,k,"MB",10,teal)
    txt(72,y+23,author,"B",9.7,navy,maxw=161)
    txt(247,y+23,label,"R",10,muted,maxw=315)
    txt(590,y+24,"\u2197","R",13,teal,"r");url(48,y,544,37,site)
ln(48,429,592,429)
block(461,"What verification means here","Selected algebraic lemmas passed Lean kernel checks through FormalGen. The full arguments also rely on written proofs, analytic estimates and numerical enclosures. In the spatial challenge, an alternative calculation agreed on 264 readings to within 4.71 \u00d7 10\u207b\u00b2\u2078. Later scales reuse the base symmetry at the emitter, limiting the independence of that control.",570)
block(595,"About the cover","The cover shows a cropped horizontal slice at height one of the 327-term trial near r = 64.45547594. The builder combines the archived coefficients with modified Bessel weights and an antisymmetric sine expansion. Teal and copper encode opposite signs. The field is normalized for display.",681)
note(697,81,"The geometry of knowability","The most useful question to ask of a perfect fit is which other wave could still have produced it. The next instrument should distinguish those survivors.")
check(pg==22 and not log)
C.save()
(here/"sources.json").write_text(json.dumps(sources,sort_keys=True,indent=2)+"\n")
print(pg,"pages,",len(sources),"source files",log)
