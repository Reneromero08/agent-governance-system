"""The fifteen observed conjugate pairs, in two fixed arrangements of the same 76 levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh figure_mera242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 multiscale representation of possible probe 7 conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard candidates and a constructed finite tensor state
OFF-FRAME: classify possible warnings on saved data under a chosen instrument model
"""
from statistics import median
from bound235 import load
from figure241 import Page, INK, QUIET, LINE, BLUE, TEAL, PAPER
from mera242 import fold
from peel227 import mode, need, save


def plot():
    v = load("mera242.json")
    raw = load("screen242.json")["results"]
    cases = {tuple(i+offset for i in d["triple"]) for tag,offset in (("new",86),("mixed",0))
             for d in raw[tag]["details"].values()}
    spectral = list(range(76))
    contrast = sorted(spectral,key=v["x_ticks"].__getitem__)
    triples = sorted(fold(cases),key=lambda t:tuple(sorted(map(contrast.index,t))))
    need(len(triples)==15,"Pairs")
    page = Page("242   /   MERA TEST","The same warnings, two ways to order 76 waves",
                "Each row connects three levels in one warning and its mirror. The same groups appear on both sides.",1)
    page.line(720,240,720,707,LINE,1.3)
    for order,x0,color,title,key in (
            (spectral,76,BLUE,"By spectral position","r"),
            (contrast,774,TEAL,"By estimated prime contrast","x")):
        page.text(x0-5,260,title,26,color,True)
        groups = [sorted(map(order.index,t)) for t in triples]
        widths = [c-a+1 for a,b,c in groups]
        need((median(widths),max(widths))==((38,52) if key=="r" else (3,4)),"Span")
        page.text(x0-5,302,f"Median span {median(widths)} positions     /     Largest {max(widths)}",20,INK,True)
        def point(i):
            return x0+7.85*i
        for t in (0,15,30,45,60,75):
            page.line(point(t),331,point(t),670,"E5E9E5",1)
            page.text(point(t),701,str(t+1),16,QUIET,False,.5)
        for j,g in enumerate(groups):
            y = 345+j*22.5
            page.line(point(0),y,point(75),y,"D9E0DE",.8)
            page.line(point(g[0]),y,point(g[-1]),y,color,2.3)
            for i in g:
                page.dot(point(i),y,4.6,PAPER)
                page.dot(point(i),y,3.35,color)
    page.text(66,796,"All 30 observed warnings fit within four neighboring levels after the reorder.",24,INK,True)
    page.text(66,843,"The order uses four calibrated wave samples per level. Four positions is an observed maximum in this archive.",19,QUIET)
    return page.png()


if __name__=="__main__":
    save("MERA242.png",plot(),mode())
