"""Render the end-of-gate 083 synthesis from the Lab archive. No new trials.

FRAME: readout
OFF-FRAME: retrospective report on supplied finite evidence
CARRIER: catalytic_tape
REPRO: python3 -B build_knowability_report.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal evidence for shared understanding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: descriptive review, no promotion
"""
import hashlib
import json
import runpy
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
import kauri_audit

ROOT = Path(__file__).resolve().parent
LAB = ROOT.parents[3]
OUT = ROOT / "Geometry_of_Knowability.pdf"
if not __debug__:
    raise RuntimeError("Keep verification enabled")


def load(file):
    return json.loads((ROOT / file).read_bytes())


kauri_audit.check()
wordfile = LAB / "EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py"
assert hashlib.sha256(wordfile.read_bytes()).hexdigest() == (
    "dbc30148a5c89749cc742806c595307b9e1786c840fdfb9843fca19d13bcf069")
words = np.array(runpy.run_path(str(wordfile))["ANCHOR_777"])[
    np.random.default_rng(92080).permutation(777)]
stats, examples = [], []
panels = load("kauri_results.json")["panels"]
for n, key in enumerate(sorted(panels)):
    rng = np.random.default_rng(92081+n)
    for p, gallery in enumerate(panels[key]["reports"]):
        rec, send = rng.permutation(128), rng.permutation(128)
        assert np.array_equal(rec[gallery["truth"]], send)
        start = 265 + 256*n + 128*p
        arms = gallery["arms"]
        one = {}
        for name, arm in arms.items():
            one[name] = (len(set(map(tuple, arm["bits"]))),
                         len(set(arm["pred"])), arm["score"])
        stats.append(one)
        data = arms["live"]
        examples.append([(words[start+send[i]], bytes(bits).hex().upper(),
                          words[start+rec[data["pred"][i]]])
                         for i, bits in enumerate(data["bits"])])
trace = [examples[j][i] for j, i in [(3,28),(3,112),(1,4),(1,69)]]
assert trace == [("intuition","6433","intuition"), ("certainty","6433","intuition"),
                 ("bird","DB10","bird"), ("horse","9FD0","bird")]


def totals(arm):
    return tuple(sum(row) for row in zip(*(s[arm] for s in stats)))


assert totals("live") == (507,366,295)
assert totals("random-white") == (512,316,194)
assert totals("wrong-refs") == (470,252,0)
assert totals("no-feedback") == (507,362,273)
search = load("kauri.holo")["geometry"]["coordinates"]["search"]
a, b = [search[k]["ledger"][57] for k in ("live","shuffle")]
assert (a["cause"],b["cause"]) == ([8,42,71,9],[24,23,70,9])
assert a["prior"] == 8 and b["prior"] == 3
assert a["tree"] == b["tree"] == ["mul",["white","mass"],["positive","best"]]
assert len(a["proxy"]) == len(b["proxy"]) == 6
assert Counter(str(x[2]) for x in a["proxy"]) == Counter(str(x[2]) for x in b["proxy"])
assert [search["live"]["ledger"][i]["withheld"] for i in (0,1,2,3,8,57)] == [13,18,35,43,44,48]
native = load("juniper_native.json")["summary"]
assert native["changed"] == 313 and native["restored"] and not native["live_errors"]
neon = load("../neon_compass_aids/neo_catalytic_bridge/wave60a_all_lanes_cpu_results.json")
rows = neon["part1_compass_nonprecompilable_signed_oracle"]["benchmarks"]
wave = [sum(r[k] for r in rows) for k in
        ("adaptive_ok","suppressed_fb_ok","resynth_fixed_ok","uncal_adaptive_ok")]
assert wave == [1536,804,927,786]
for x,y,z in product([0,1],repeat=3):
    v,w = y,z
    for step in "BABA":
        if step == "B":
            v ^= w
        else:
            w ^= x
    assert (v,w) == (y^x,z)

for alias, face in dict(R="Sans",B="Sans-Bold",S="Serif",I="Serif-Italic",
                        M="SansMono",D="SansMono-Bold").items():
    fm.registerFont(TTFont(alias, "/usr/share/fonts/truetype/dejavu/DejaVu"+face+".ttf"))
W,H = 612, 828
L,R = 46,566
ink = "#102838"
navy = "#102C3E"
green = "#006D67"
teal = "#68E2C4"
rust = "#A73B1E"
coral = "#FFA983"
grey = "#48616F"
line = "#C8D7DA"
mist = "#EBF4F1"
sand = "#FAECE2"
white = "#FFFFFF"
slate = "#355061"
c = Canvas(str(OUT),pagesize=(W,H),invariant=1, pageCompression=1)
c.setCreator("Compass research / build_knowability_report.py")
c.setDateFormatter(lambda *args: "D:20261222230000Z")
c.setTitle("The Geometry of Knowability | Final report through Compass gate 083")
c.setAuthor("Compass research / CAT_CAS Lab")
c.setSubject("What can an observer distinguish, interpret and use?")
page = 0


def rect(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def dot(x,y,r,color):
    c.setFillColor(HexColor(color))
    c.circle(x,H-y,r,stroke=0,fill=1)


def rule(x,y,x2,y2,color=line,width=.7):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x,H-y,x2,H-y2)


def txt(x,y,t,font="R",size=11,col=ink,align="l"):
    w = fm.stringWidth(t,font,size)
    x -= w * dict(l=0,r=1,m=.5)[align]
    if x < 0 or x+w > W or y>H:
        raise ValueError((page,x,y,t))
    c.setFillColor(HexColor(col))
    c.setFont(font,size)
    c.drawString(x,H-y,t)


def para(y,t,x=L,w=520,size=11.15,leading=16.5,col=ink,font="R",end=None):
    for row in simpleSplit(t,font,size,w):
        txt(x,y,row,font,size,col)
        y += leading
    if end and y-leading > end:
        raise ValueError((page,t[:35],y-leading,end))
    return y


def label(y,t,x=L,col=green):
    txt(x,y,t.upper(),"D",9.4,col)


def begin(section,title,deck,source):
    global page
    page += 1
    c.bookmarkPage(str(page))
    c.addOutlineEntry(title,str(page))
    label(36,"COMPASS    /    "+section)
    txt(R,36,"CAT_CAS     /     083","M",9,grey,"r")
    rule(L,49,R,49)
    size = min(28,520/fm.stringWidth(title,"S",1))
    txt(L,90,title,"S",size)
    para(120,deck,size=12.1,leading=17.5,col=grey,end=158)
    rule(L,779,R,779)
    assert fm.stringWidth(source,"R",8.4)<438, (page,source)
    txt(L,799,source,"R",8.4,grey)
    txt(R,799,"%02d    /    14" % page,"D",9,ink,"r")


def note(y,h,title,body,light=False):
    rect(L,y,520,h,mist if light else navy)
    label(y+22,title,L+16,green if light else teal)
    para(y+45,body,L+16,485,10.9,15.8,ink if light else white,end=y+h-10)


def table(y,heads,items,xs,dy=28,accent=-1,sz=10.6):
    for j,(x,t) in enumerate(zip(xs,heads)):
        txt(x,y,t,"B",9,grey,"r" if j else "l")
    rule(L,y+9,R,y+9,slate)
    for i,item in enumerate(items):
        v = y+(i+1)*dy
        if i == accent:
            rect(L-4,v-dy+9,528,dy,mist)
        for j,(x,t) in enumerate(zip(xs,item)):
            txt(x,v,str(t),"B" if i==accent else "R",sz,
                green if i==accent else ink,"r" if j else "l")
        rule(L,v+9,R,v+9)


def bars(y,items,maximum,x=236,step=28):
    for i,(name,count,color) in enumerate(items):
        v = y+i*step
        txt(L,v,name,"R",10.5)
        rect(x,v-10,278,11,"#E5EDEF")
        rect(x,v-10,278*count/maximum,11,color)
        txt(R,v,str(count),"D",11,color,"r")


def bits(x,y,h,sz=12,on=green,off="#DBE6E7"):
    for i,bit in enumerate(f"{int(h,16):016b}"):
        rect(x+i*sz+(i//4)*4,y,sz-2,sz-2,on if bit=="1" else off)


def close():
    c.showPage()


page = 1
c.bookmarkPage("1")
c.addOutlineEntry("The Geometry of Knowability","1")
rect(0,0,W,H,navy)
txt(L,46,"CAT_CAS    /    BIRTH OF A COMPASS","D",10,teal)
txt(R,46,"FINAL REPORT    083","M",10,white,"r")
rule(L,64,R,64,slate)
txt(L,152,"The Geometry","S",51,white)
txt(L,213,"of Knowability","S",51,white)
para(259,"What can an observer distinguish, interpret and use?",size=15,col=teal)
# The motif encodes scored replies, in acquisition order.
for i,(word,h,pred) in enumerate(trace):
    v = 355+i*46+(22 if i>=2 else 0)
    tone = teal if i<2 else coral
    txt(L,v+14,word,"S",15,white)
    bits(149,v,h,17,tone,"#345466")
    txt(450,v+14,"\u2192","R",14,tone)
    txt(480,v+14,pred,"S",15,white)
for x,title in [(L,"HIDDEN WORD"),(149,"SIXTEEN REPLIES"),(480,"GUESS")]:
    txt(x,330,title,"M",9,"#BACDD1")
txt(L,564,"Each bright square is a yes. These four records come from Kauri. See page 9.","R",10,"#C6D9DE")
rule(L,608,R,608,slate)
para(650,"Two words can sound identical to an instrument. Two different signals can lead a receiver to the same word. The difference tells us where to look for a repair.",w=512,size=15.4,leading=23,col=white,font="S",end=745)
txt(L,788,"COMPASS RESEARCH     /     EVIDENCE THROUGH 22 DEC 2026","D",9,teal)
close()

begin("Synthesis","How close are we?",
      "The Lab can prove what an observer cannot tell apart in several finite systems. The harder problem is getting the observer to diagnose its own failure and design the next experiment.",
      "Reading guide   /   [1\u20138] refer to the evidence register on page 14.")
label(187,"The strongest result")
para(210,"The Compass is the part of an observer that chooses or builds its next experiment. Given a lamp and two materials, it built one test inside another and separated states that every one-step test confused. Blocking what the first test did destroyed the later distinctions. Deleting its saved recipe let the learner rediscover it. That difference matters for any claim about cumulative learning. [4]",end=286)
label(317,"What the evidence supports")
for i,(name,status,detail,pn) in enumerate([
        ("Limits of perception","Proved in finite models","Complementary switch states survive every allowed flip.",3),
        ("Reliable action","Proved under shared dynamics","Observers can copy a policy while disagreeing on names.",5),
        ("Instrument construction","Demonstrated in one deep case","A second probe used a first probe inside a supplied grammar.",6),
        ("Feedback and calibration","Verified in separate settings","A controller can follow a route whose rules we supplied.",7),
        ("Independent invention","Open","The best Kauri program survived scrambled ancestry.",10)]):
    y = 345+i*60
    rule(L,y-11,R,y-11)
    txt(L,y+6,name,"B",11.2)
    txt(239,y+6,status,"B",10.2,rust if i==4 else green)
    txt(L,y+25,detail,"R",10.25,grey)
    c.linkRect("See page "+str(pn),str(pn),(L,H-y-32,R,H-y+10),relative=0,thickness=0)
    txt(R,y+6,"%02d  \u2192"%pn,"M",10,grey,"r")
note(651,106,"The research judgment",
     "Kauri identified 295 of 512 words. The strongest comparisons reached 304. No case passed the invention test. We still need a chain where an earlier discovery changes which experiment the learner can build next and that benefit transfers to unfamiliar tasks.")
close()

begin("01    /    Observability","Six and thirty-five look alike",
      "Imagine four hidden switches worth 2, 3, 5 and 7. The product of the active switches is an address. The meter reports the larger address divided by the smaller after a move. [1]",
      "[1]   The Geometry of Knowability   /   Four switches and the borrowed switch")
label(183,"16 physical addresses")
label(183,"8 observable pairs",350)
pts = {}
for v in product((0,1),repeat=4):
    i,j,k,l = v
    pts[v] = (63+126*i+34*k+74*l, 237+94*j-28*k+51*l)
assert all((x-a)**2 + (y-b)**2 > 24**2 for i,(x,y) in pts.items()
           for j,(a,b) in pts.items() if i!=j)
for v,pt in pts.items():
    for j in range(4):
        if v[j]==0:
            u = list(v)
            u[j]=1
            rule(*pt,*pts[tuple(u)],"#72919C" if j!=3 else line,1.1)
for v,(x,y) in pts.items():
    addr = prod(q for q,i in zip((2,3,5,7),v) if i)
    color = (green if addr==6 else rust) if addr in [6,35] else white
    dot(x,y,12,slate if color==white else color)
    dot(x,y,11.3,color)
    txt(x,y+3,str(addr),"D",9,ink if color==white else white,"m")
for i,num in enumerate([1,2,3,5,6,7,10,14]):
    y = 208+i*23
    if num==6:
        rect(346,y-13,213,19,mist)
    for x,t in [(372,num),(410,"\u2194"),(446,210//num)]:
        txt(x,y,str(t),"D",10.5,green if num==6 else ink,"m")
    t = " ".join("+" if (num%2==0)==(num%q==0) else "\u2212" for q in (3,5,7))
    txt(514,y,t,"M",10.6,grey,"m")
para(411,"Each edge flips one switch. At right, + means agreement with switch 2 and \u2212 means disagreement, in order 3, 5, 7. Each comparison starts from the same restored address.",size=9.5,leading=14,col=grey)
label(466,"Why even an adaptive observer gets stuck")
para(490,"Flip switch 2. From 6 the address falls to 3. From 35 it rises to 70. Both readings are 2. Complementing the switches sends x to 210/x and commutes with every flip. The meter discards the direction, so it gives the same reply at each step. By induction, any policy choosing the next flip from earlier replies also stays tied.",end=561)
para(589,"Flip two switches together to learn whether they agree. For 2 and 3 the ratio is 6 for agreement and 3/2 otherwise. Three comparisons recover all four positions up to simultaneous reversal. That proves both the limit and its attainability.",end=642)
note(661,98,"A constructive escape   /   extra access required",
     "Let A toggle a borrowed bit z when switch 2 is on. Let B toggle switch 3 if z is on. B A B A restores z and toggles 3 by z XOR (z XOR x\u2082) = x\u2082. A changed comparison reveals x\u2082. Reverse the sequence to restore the panel. A supplies the missing asymmetry.")
close()


begin("02    /    Confidence","The best plan changes twice",
      "A wiring m reorders four ports and can reverse signs. Each of 24 \xd7 16 wirings is equally likely. A plan draws a probe a. Seeing m\u207b\xb9am, how often can we confidently say whether the first two signs agree for input ++++? [1]",
      "[1]   Four-port confidence example   /   Coverage averages over probe draws and wirings.")
label(186,"Share of cases with enough confidence")
for j,(key,color) in enumerate([("Plan A",green),("Plan B",rust)]):
    rect(403+86*j,178,11,9,color)
    txt(420+86*j,186,key,"B",9.5,color)
for k in range(5):
    y = 391-k*41
    txt(82,y+3,str(25*k)+"%","M",9,grey,"r")
    rule(92,y,560,y)
for i,(x,key,aa,bb) in enumerate([(166,"At least 2/3",1,5/6),(326,"At least 75%",.25,5/6),
                                  (486,"Certain",.25,1/6)]):
    for j,(value,col) in enumerate([(aa,green),(bb,rust)]):
        u = x-26+52*j
        rect(u-23,391-value*164,46,value*164,col)
        rect(u-21,374-value*164,42,12,white)
        txt(u,384-value*164,("%g"%round(value*100,1))+"%","B",10,col,"m")
    txt(x,413,key,"B",10,ink,"m")
    txt(x,432,["A leads","B leads","A leads"][i],"M",9.8,green if i!=1 else rust,"m")
label(477,"Averages erase a decision")
para(501,"Plan A is certain one quarter of the time and reaches two-thirds confidence otherwise. Plan B ties half against half in one case out of six, reaches 75% in four out of six, and is certain in the remaining sixth. Both average 75% confidence. Both have variance 1/48.",end=554)
para(587,"At a 75% requirement, A qualifies 25% of the time and B qualifies 83.33%. A fair coin choosing between them gives 54.17% coverage. The Living Formula scores both plans equally. It loses the distinction that matters at this threshold.",end=638)
note(661,97,"Why the tesseract and the tetrahedron both appear",
     "The tesseract describes four switch positions varying independently. Its 384 signed symmetries describe possible wirings. The confidence tetrahedron describes mixtures of experiment outcomes at three thresholds. Each shape answers a different question.",True)
close()

begin("03    /    Shared consequences","Two names, one physical move",
      "One observer demonstrates how to choose between two motors on eight states. The other knows both machines share a transition law. Its state labels and motor names are private. [3]",
      "[3]   Consequences   /   Eight-state cycle with shared dynamics and private labels")
label(184,"An actual three-call trace")
para(207,"The receiver tests 0 \u2192 6, then 6 \u2192 1, then 3 \u2192 7. Two explanations remain for how to interpret the message. Reversing the motor convention flips every bit.",end=243)
rect(L,267,520,111,mist)
for x,s in [(62,"Message"),(246,"Motor convention"),(447,"Local policy")]:
    txt(x,289,s,"B",9.8,grey)
for i,(message,polarity) in enumerate([("11100001","Unchanged"),("00011110","Reversed")]):
    v = 320+i*33
    txt(62,v,message,"D",13)
    txt(246,v,polarity,"R",11.8)
    txt(404,v,"\u2192","R",14,grey)
    txt(447,v,"11100001","D",13,green)
para(403,"Both instructions lead to the same local policy, including at untouched states 2, 4 and 5. The receiver can copy all eight actions while the motor names remain unresolved.",end=442)
label(470,"Full information within the interface   /   2,520 possible loops")
x = L
for w,cl in [(1440,green),(288,"#4F8B9C"),(792,rust)]:
    width = 520*w/2520
    rect(x,487,width,31,cl)
    txt(x+width/2,507,format(w,","),"D",11,white,"m")
    x += width
for i,(s,col) in enumerate([("Names resolved",green),("Names ambiguous","#396879"),("Policies conflict",rust)]):
    u = [L,243,432][i]
    rect(u,535,9,9,col)
    txt(u+15,544,s,"B",9.5,col)
para(574,"The first two groups permit exact copying. In the last 792 loops, even the complete transition tables leave conflicting policies. The observer would need an additional reference or a less demanding task.",end=620)
note(648,110,"When choosing the trial matters",
     "Across 241,920 enumerated cases, choosing trials to reduce policy conflicts certified 144,552 cases versus 101,976 from fixed origins, using 688,524 versus 697,824 calls. Of the adaptive successes, 51,300 retained both ambiguities. These counts include symmetry duplicates.")
close()

begin("04    /    Growth","A test becomes an ingredient",
      "Growth gave the Compass two materials, a and b, a reversible operation F and a lamp L. Its goal was to predict the lamp for every recipe. Here is its strongest fresh start. [4]",
      "[4]   Growth   /   sparse12, index 1. Counts are cumulative lamp readings in the fresh run.")
label(185,"One five-state world")
for i,(n,title,detail) in enumerate([
    ("7","P(X) = L(F(X, a))","U = F(a, a) and b were both dark. Combining each with a separated them."),
    ("169","Q(X) = P(F(U, X))","V = F(b, U) and b survived every one-step test, even with any reachable partner. Q separated them."),
    ("542","A second use of P","Another depth-two test appeared. The two children share a parent. The longest chain still has depth two."),
    ("2,843","Final check","The five-state model predicted all finite recipes correctly. Construction and verification used 57,566 operations.")]):
    v = 221+76*i
    if i < 3:
        rule(116,v,116,v+76,line,2)
    dot(116,v,5,green if i<2 else slate)
    txt(97,v+4,n,"D",11.5,green,"r")
    txt(137,v+3,title,"B",11.8)
    para(v+22,detail,137,427,10.2,14.4,grey,end=v+54)
label(519,"What did the previous world contribute?")
para(542,"The persistent learner brought P from an earlier failure. Removing that saved recipe still let it recover both children. Blocking P\u2019s behavior, including equivalent rewrites and complements, lost both. That result establishes a dependence for this planner under these limits.",end=596)
table(629,["48 test worlds","Persistent","Fresh","One-step control"],[
    ("Exact models",28,28,23),("Dense panel alone","0 / 16","0 / 16","0 / 16")],
    [L,290,395,R],dy=25,accent=0)
para(723,"We supplied the rule for challenging failed substitutions, the permitted compositions and the stopping budget. The learner chose its tests. Only one correct fresh run showed a two-step chain. Both recursive arms solved the same 28 worlds.",size=10.35,leading=14.5,end=763)
close()

begin("05    /    Implementation","When does feedback matter?",
      "Two Lab results put different parts of the learning loop under a microscope. One verifies a prediction about real software weights. The other measures what live answers buy inside an engineered tree.",
      "[5]   Juniper native verification     /     [6]   Neon Wave 60A, independent board evidence")
label(184,"Juniper   /   an isolated Eigen Buddy adapter")
txt(L,231,"625 / 625","S",32,green)
txt(318,231,"313 / 625","S",32,rust)
txt(L,252,"Main signs matched predictions","B",10)
txt(318,252,"Signs changed at half scale","B",10)
para(282,"Both command lists were fixed before reading the new answers. The main observations contradicted each of six competing histories on at least 104 commands. The driver verified restoration of the warm state. No deployed weights changed. The adapter executed a useful test that could be written in advance. [5]",end=341)
rule(L,369,R,369)
label(398,"Wave 60A   /   correct terminal bits out of 1,536")
bars(430,list(zip(["Calibrated and adaptive","Frozen route","Fixed list of leaves","Uncalibrated adaptive"],wave,[green,slate,slate,slate])),1536)
para(557,"In six simulated conditions a sign selects the next branch. A comparison of two opposite probes gives one routing bit. Following four or five branches and reading the final bit worked on every trial. A frozen route frequently reached the wrong leaf. The fixed list even gets credit for knowing when it hit the active leaf. [6]",end=622)
note(656,104,"What the source code adds",
     "Training reads the true sign of every port in 256 calibration episodes. The designer supplies the tree traversal and the paired comparator. This is strong evidence for feedback with supervision. It leaves open whether an observer could discover the routing rule or the calibration on its own.")
close()


begin("06    /    Kauri","Sixteen questions for one word",
      "Can a receiver identify a word encoded by a different model? Kauri tested a learned questioning program on four blinded lists of 128 candidate words. The program was sealed before encoding any test word. [7]",
      "[7]   Kauri gate 083   /   Two disjoint word banks, two galleries per bank, exact finite counts")
label(184,"The exchange   /   each trial starts fresh")
rect(L,201,520,97,mist)
txt(61,230,"Sender","B",13)
txt(61,251,"One hidden word","R",10)
txt(61,269,"128 references","R",10)
txt(422,230,"Receiver","B",13)
txt(422,251,"128 candidates","R",10)
txt(422,269,"128 references","R",10)
txt(291,224,"128 weights + threshold","M",9,green,"m")
rule(179,236,402,236,green,1.4)
rule(179,236,187,232,green,1.4)
rule(179,236,187,240,green,1.4)
rule(179,259,402,259,rust,1.4)
rule(402,259,394,255,rust,1.4)
rule(402,259,394,263,rust,1.4)
txt(291,278,"1 bit   /   w \xb7 s > b ?","M",9,rust,"m")
para(324,"The sender holds a similarity vector s over paired references. The receiver predicts replies from its own candidates and both reference similarity matrices. The receiver never sees the sender\u2019s candidate vectors or the correct row order. Search used 137 development words, separate from all tests and references.",end=382)
label(414,"Correct identifications   /   256 per row")
table(440,["Sender to receiver","Live","Best rival","Gap","Needed"],[
    ("MPNet to paraphrase MiniLM",96,101,"\u22125","+13"),
    ("Multi-QA MiniLM to all-MiniLM",199,203,"\u22124","+13")],[L,313,406,478,R],dy=28,sz=10.5)
para(533,"Contrast and variance tied for first in the MPNet bank. A single-generation search led in Multi-QA. Summing those per-bank winners gives 304 versus 295 for Compass. The preregistration required a win in each bank and eight qualifying causal rescues per bank. Both recorded zero rescues. Search scored 2,880 proposals across five conditions.",end=596)
note(625,133,"Decision   /   stop local tuning",
     "The starting language could only ask whether a raw similarity was positive. Across all 128 raw signs, MPNet yielded 2 distinct profiles in one gallery and 1 in the other. Multi-QA yielded 128 and 126. One gallery already separated everyone, violating the required obstruction. A 16-bit reply budget still cost 8,256 bytes of requests per word. This protocol offers no demonstrated bandwidth saving.",True)
close()

begin("07    /    Failure analysis","Where did 217 errors enter?",
      "Follow the four words from the cover. Compare replies only within a gallery. Each row shows the hidden target, the 16 answers in order, their hexadecimal shorthand and the receiver\u2019s final guess. [7, 8]",
      "[7, 8]   Blinded sender rows 28 and 112 in Multi-QA 2, then 4 and 69 in MPNet 2. Zero-based.")
for i,(word,h,pred) in enumerate(trace):
    v = 218+i*27+64*(i//2)
    tone = green if i<2 else rust
    if i%2==0:
        label(v-26,["Same replies   /   Multi-QA 2","Different replies   /   MPNet 2"][i//2],col=tone)
    txt(L,v,word,"S",12.5)
    bits(146,v-11,h,13,tone)
    txt(395,v,h,"D",10.5,tone)
    txt(444,v,"\u2192","R",13,grey)
    txt(474,v,pred,"B",11.2)
para(275,"One reply history forces one guess. At least one of these targets must lose.",size=10.15,col=grey)
para(393,"Here the observations differ. The receiver still maps both histories to one identity.",size=10.15,col=grey)
label(437,"Accounting for every target")
table(462,["Gallery","Targets N","Histories U","Guesses V","Correct W"],
      [(name,128,*s["live"]) for name,s in zip(["MPNet 1","MPNet 2","Multi-QA 1","Multi-QA 2"],stats)]
      +[("Within-list sum",512,*totals("live"))],[L,228,340,452,R],dy=23,accent=4)
txt(L,625,"512 \u2212 295   =   5   +   141   +   71","S",20)
para(655,"The five losses from N \u2212 U are unavoidable for a deterministic decoder limited to the recorded histories and gallery. Different histories sharing guesses reduce the count by U \u2212 V = 141. Another V \u2212 W = 71 distinct guesses never score a hit.",end=710)
para(726,"This identity describes the record. It does not show that 212 more answers can be recovered without new information. A lookup built from the hidden labels would leak the answer.",size=10.3,leading=15,col=rust,font="B",end=762)
close()

begin("08    /    Causal audit","The same winner, twice",
      "Do better questions come from learning what an earlier instrument missed? Two checks separate a useful questioning strategy from a discovery that requires its predecessor. [7, 8]",
      "[7, 8]   Kauri controls and program ledger   /   Additional comparisons are retrospective.")
label(180,"A   /   How much did unique replies buy?")
table(208,["Question strategy","Histories","Guesses","Correct"],
    [(name,*totals(k)) for name,k in [("Random directions","random-white"),("Compass","live"),
                                      ("Feedback withheld","no-feedback"),("Shifted references","wrong-refs")]],
    [L,335,450,R],dy=25,accent=1)
para(346,"Seeded random directions with a whitened predictor and adaptive thresholds produced 512 distinct histories and only 194 hits. Compass gained 101 hits with five fewer histories. Cycling the sender\u2019s references broke every match. These controls show why the reference correspondence matters.",end=405)
para(430,"Keeping replies for decoding while withholding them from question selection cost 22 net hits. Feedback gained 50 and lost 50 in MPNet. It gained 55 and lost 33 in Multi-QA. The aggregate hides two different outcomes.",end=477)
label(510,"B   /   What generated the winning program?")
for j,(tag,detail) in enumerate([("Live search   /   program 8","Case 8    \xb7    target 42    \xb7    guess 71"),
                                ("Shuffled parents   /   program 3","Case 24    \xb7    target 23    \xb7    guess 70")]):
    x = L+j*267
    rect(x,525,253,57,mist)
    txt(x+10,546,tag,"B",10.2)
    txt(x+10,566,detail,"R",9.5,grey)
    rule(x+126,582,306,603,green,1.1)
rect(L,603,520,49,navy)
txt(306,622,"SAME SIX EXPRESSIONS    /    SAME WINNER AT TRIAL 57","D",9.8,teal,"m")
txt(306,640,"mul(white(mass), positive(best))","M",10.5,white,"m")
para(679,"The two mistakes changed the scores and ranking of proposals. The six candidate expressions were identical as a set. Both searches chose a formula that called no parent. It scored 48/64 on reused validation data, tying flat search. Shuffling reused outputs left all transfer decisions unchanged. This winner gives no evidence that the earlier instrument was necessary.",size=10.75,leading=15.6,end=760)
close()


begin("09    /    Synthesis","The observer has unknowns, too",
      "A lamp reporting the direction of a switch flip can separate 6 from 35 if we know its wiring. A known increase calibrates it. That experiment can teach us nothing about the address and still determine the value of every future reading. [1]",
      "Derivation   /   Finite deterministic settings, fixed interface and budget, complete public transcript")
label(185,"Start with the canon")
txt(L,222,"T(x) = T(y)    \u21d2    Q(x) = Q(y)","S",19,green)
para(253,"A transcript T settles question Q exactly when every state producing that record agrees on the answer. Otherwise the same evidence would force a decoder to give two answers. If the condition holds, assign the common answer to each reachable record.",end=310)
label(341,"Include the dictionary in the possible world")
txt(L,376,"T(x, \u03b8) = T(y, \u03c6)    \u21d2    Q(x, \u03b8) = Q(y, \u03c6)","S",18,green)
para(404,"Here \u03b8 and \u03c6 are possible response laws or translations. Include every public calibration, action, reply and available reference in T. A decoder that exists separately for each wiring may fail when asked to work across all wirings still consistent with the evidence.",end=458)
table(493,["Possible world","Hidden value","Lamp convention","Reading"],[
    ("A","Increase","Bright means up","Bright"),
    ("B","Decrease","Bright means down","Bright")],[L,262,441,R],dy=25,sz=10.1)
para(579,"Under either convention the lamp distinguishes both values. Across conventions, \u201cbright\u201d alone cannot settle the direction. This example establishes a logical possibility. It does not prove that Kauri admits two such translations after calibration.",size=10.55,leading=15,end=626)
note(650,108,"A weaker question can be exactly answerable",
     "Let V be all worlds fitting the record. For each world w, let A(w) be its acceptable actions. When V is nonempty, a guaranteed action exists exactly when all A(w) share a member. Choose that member. If V is empty, check the assumptions or data. If the sets are disjoint, seek evidence or abstain.")
close()

begin("10    /    Interpretation","Zero bits alone, one bit together",
      "Why might the Compass ignore the most useful experiment? A measurement can be worthless for identifying the target immediately and indispensable for understanding another measurement. Here is a finite example.",
      "Worked deduction from the calibration example on page 11   /   No learner was run on this example.")
label(185,"Two unknown bits   /   four equally likely worlds")
para(209,"Let X be the true direction, with 1 for up. Let Z be 1 if the lamp is reversed. Assume fair, independent bits and stable wiring. The reading is Y = X XOR Z. A known downward test gives C = Z. Keep both observations.",end=257)
table(290,["Direction X","Reversed Z","Reading Y","Calibration C","Y XOR C"],
      [(x,z,x^z,z,(x^z)^z) for x,z in product([0,1],repeat=2)],
      [L,225,333,463,R],dy=24,sz=10.8)
para(424,"Read down either observation column. Each value occurs once with X = 0 and once with X = 1. Even the best guess is right only half the time. Read both columns together and the last column recovers X in every row.",end=469)
rect(L,489,520,56,mist)
txt(306,524,"I(X ; Y) = I(X ; C) = 0      \xb7      I(X ; Y, C) = 1 bit","S",15,green,"m")
label(575,"An invariant in Generative Platonism")
para(599,"Here I measures information about X in bits. A rule survives the change of convention. Reverse the lamp and both readings flip, yet their XOR stays fixed. The rule predicts what a differently wired observer will recover. That is a testable version of shared structure. The larger metaphysical claim remains open.",end=652)
para(685,"A planner that discards every zero-gain first move loses both paths to certainty here. It should ask which later readings a calibration would make useful. This example identifies a risk for greedy search. It does not diagnose the cause of Kauri\u2019s errors.",size=11.35,leading=17.5,col=ink,end=753)
close()

begin("11    /    Research decision","What would change the verdict?",
      "The Catalytic Singularity asks whether a system can explain how its own access changed. The Lab has bounded examples of stages 1\u20133. Integration, self-revision and recursive expansion remain open. Here is a proposed test. [2]",
      "Prospective only   /   No new trial, preregistration, promotion or change to the frozen 083 decision")
label(188,"The chain to demonstrate")
for i,(h,t) in enumerate([
        ("Locate the ambiguity",
         "Preserve competing explanations of one failure. Require identical public histories so far and incompatible consequences. Give the learner access to the evidence, with the answer key withheld."),
        ("Make a prediction before observing",
         "Let the learner propose a legal experiment and record its predictions under both explanations. Require a different later experiment on each branch. Test each branch in a realizable world."),
        ("Intervene on the discovery",
         "Retain all older evidence. Remove or replace only the new consequence. Allow reconstruction from scratch under the same budget. Test whether the next capability disappears and returns when the evidence is restored."),
        ("Separate capability from advantage",
         "Score held-out success and causal dependence separately from cost. Compare the strongest fixed schedule, an adaptive analytic policy and a fresh compiler. Count setup, search, memory, requests, replies, resets and failed trials.")]):
    y=222+i*96
    txt(L,y+6,"0"+str(i+1),"S",19,green)
    txt(93,y+3,h,"B",11.75)
    para(y+23,t,93,473,10.35,14.6,end=y+72)
rule(L,602,R,602)
label(626,"How to interpret a failure")
para(650,"If earlier evidence regenerates the capability, measure the savings from reuse. If a fixed schedule ties, adaptive discovery remains unproved. If competing explanations survive every permitted experiment, establish that limit and look for an action they share.",size=10.7,leading=15,end=705)
para(730,"The test of an invariant is whether it lets the learner predict a consequence in a frame it has never seen.",size=14,leading=19,font="S",col=green,end=766)
close()

begin("Appendix    /    Evidence","Evidence and replay guide",
      "The report closes a research checkpoint through gate 083. It combines exact finite arguments, archived trials and retrospective comparisons. It makes no population estimates or claim of general autonomy.",
      "CAT_CAS   /   Compass research     \u2022     Report edition 1     \u2022     Lab evidence snapshot 64dbef35a")
for i,(name,body) in enumerate([
    ("Canon and four-port geometry",
     "THE_GEOMETRY_OF_KNOWABILITY.md and ../geometry_of_knowability/README.md. Pages 3\u20134 redraw the examples. The builder checks all eight inputs to the borrowed-bit sequence."),
    ("Program objective",
     "Ra\xfal R. Romero, The Catalytic Singularity, \xa7\xa717\u201319, CAT_CAS/Core/Canon/Catalysis in the vault. Pages 2 and 13 give a research assessment. No formal stage certification is implied."),
    ("Agreement on actions",
     "consequences.md and check_consequence.py. The exact enumeration uses 2,520 loops \xd7 48 state maps \xd7 2 motor conventions. Replay reproduced the counts and the three-call example."),
    ("Growth",
     "growth.md, growth_results.json and replay_growth.py. The independent replay checked 264 tables, including the 216 three-state cases, and the intervention on the inherited probe."),
    ("Native adapter",
     "juniper.md, juniper_native_results.md and juniper_native.json. The chart uses the archived sign checks and restoration verdict. The adapter was not retrained for this report."),
    ("Independent routing experiment",
     "Neon board card NEON-20261222221800. Under ../neon_compass_aids/neo_catalytic_bridge, see wave60a_compass_adaptive_oracle.c and wave60a_all_lanes_cpu_results.json. Six rows summed here. Calibration and routing inspected in source."),
    ("Kauri gate and replay",
     "KAURI_TEST.md, kauri.md, kauri_pairs.json and Lab _research/gates/compass-counterfactual/083.plan.json. Plan f452ff308, code 4c7f71bab, seal 45ae8bd85, result 268eec4fe. Offline replay used stored vectors. No encoder weights were downloaded."),
    ("Additional ledger analysis",
     "kauri_results.json, kauri.holo, kauri_audit.py and build_knowability_report.py. Reconstruct words with seeds 92080\u201392082. Compare expanded proposals as multisets. These examples and the trial 57 pool comparison are post hoc.")]):
    y=179+i*65+(9 if i==7 else 0)
    txt(L,y,"[%d]"%(i+1),"D",10.1,green)
    txt(81,y,name,"B",10.4)
    para(y+16,body,81,485,9.45,12.45,col=grey,end=y+54)
rect(L,703,520,62,navy)
txt(60,720,"FROM THE KNOWABILITY_REPORTS DIRECTORY","D",8.7,teal)
txt(60,735,"bash kauri.sh check   &&   python3 -B kauri_audit.py","M",9.3,white)
txt(60,751,"python3 -B build_knowability_report.py    # NumPy, ReportLab, DejaVu","M",9.25,white)
close()
assert page == 14
c.save()
print(OUT)
