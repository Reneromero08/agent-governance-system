"""Gas records requested at each spectral interval in the frozen-data replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_band242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on the saved candidates from 239 to 242
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from bound235 import load
from figure241 import Page, INK, QUIET, LINE, TEAL
from figure242 import rect
from peel227 import need, save, mode

LATER,SKIP = "AE561C","D0DBDE"


def plot():
    v = load("band_audit242.json")
    case = v["cases"]["fit"]
    r = [float(s) for s in v["seeds"] for _ in (1,-1)]
    when = {i:step["start"] for step in case["log"] for i in step["rows"]}
    need(len(when)==84 and len(v["actual"])==16 and len(v["nominal"])==36,"Counts")
    need(case["deferred"]==[39,40,43] and case["untouched"]==[43],"Intervals")
    p = Page("242   /   BAND REPLAY","One interval needed no gas readings",
             "The locator still ran. We used its estimates to decide which of 120 gas records to request.",1)
    for u,color,title in [(67,TEAL,"Requested on arrival"),(410,LATER,"Requested later"),
                          (722,SKIP,"Never requested")]:
        rect(p,u,244,22,17,color)
        p.text(u+33,259,title,19,INK,True)
    p.text(1370,259,"Each block is one record",18,QUIET,False,1)
    p.text(69,320,"Records used / available",17,QUIET)
    for j,k in enumerate(range(37,51)):
        x = 114+93*j
        ids = [i for i in range(len(r)) if k<=r[i]<k+1]
        now = sum(when.get(i)==k for i in ids)
        total = sum(i in when for i in ids)
        if k==43:
            need(len(ids)==8 and total==0,"Skipped interval")
            rect(p,x-42,339,84,340,"E2EFEB")
        colors = [TEAL]*now+[LATER]*(total-now)+[SKIP]*(len(ids)-total)
        for m,color in enumerate(colors):
            rect(p,x-29,598-m*15,58,12,color)
        p.text(x,592-15*len(ids),str(total)+" / "+str(len(ids)),17,
               TEAL if k==43 else INK,k==43,.5)
        p.text(x,649,str(k),21,TEAL if k==43 else INK,True,.5)
    p.line(67,618,1372,618,LINE,1)
    p.text(67,710,"Each column starts at the number shown and ends just before the next integer.",18,QUIET)
    p.text(67,794,"39\u201340 and 40\u201341 were needed later. All eight records in 43\u201344 stayed unread.",23,INK,True)
    p.text(67,842,"All 36 warnings survived. This replay assumes the estimated prime contrast is within 0.01 of its true value.",19,QUIET)
    return p.png()


if __name__=="__main__":
    save("BAND_AUDIT242.png",plot(),mode())
