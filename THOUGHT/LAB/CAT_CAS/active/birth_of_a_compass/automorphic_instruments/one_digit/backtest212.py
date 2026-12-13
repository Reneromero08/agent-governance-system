"""Apply the 108 placement and wave decisions to all earlier packets before grading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh backtest212.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

import band208
import band210
import batch210
import digitbase
from band212 import committed, finish, options, pins, require
from bracket212 import stop
from choose188 import blind_map
import shift212 as shift
from verify_shift212 import decide, EPS, wave_box

BANDS = (208,210)
INPUT = ("eleven","extension","predictions")
SRC = ("backtest212.py","BACKTEST212.md","batch210.py","band210.py","band208.py","shift212.py",
       "bracket212.py","verify_shift212.py","gas_boxes208.py","gas_gap208.py","score198.py","gas196.py",
       "grade_shift212.py","reflect212.py","choose188.py","four208.py","forecast206.py","pairbox206.py",
       "../hidden_41/design.py","shift_proofs.json")


def inputs(band):
    return band208.check if band==208 else batch210.both


def older(ks):
    return [f"t{b}_{batch210.alt(k) if b==210 else k}.json" for b in BANDS for k in ks]


def predict(job):
    b,i,packet,extension,wave = job
    require(not wave["abstained"] and extension is not None,"Missing supplement")
    trial = shift.predict((packet,extension))
    fit = trial["answers"]["108"]
    require(trial["union"]==61,"Must evaluate only one placement")
    menu = stop((fit["weights"],wave["ratios"]))
    guide = wave_box(wave["ratios"],fit["weights"])
    choice = menu["choice"]
    lo,hi = guide[choice]
    second = min(a for p,(a,c) in guide.items() if p!=choice)
    require(hi<second,"Ambiguous minimum")
    decisions = {k:decide(lo,hi,e)[0] for k,e in EPS.items()}
    return dict(band=b,packet=i,retry=b==210 and i in batch210.SECONDARY,receipt=trial["receipt"],r=trial["r"],
                fit=fit,guide=menu,decisions=decisions,bracket=list(map(str,(lo,hi,second))))


def run(args):
    committed("shift_proofs")
    src = dict(pins(*SRC),**digitbase.pins(*older(INPUT),"t210_retry.json"))
    jobs = []
    for b in BANDS:
        packets,ext,waves = [inputs(b)(k+".json") for k in INPUT]
        require(tuple(packets["primes"])==shift.P[:11],"Input length")
        jobs.extend((b,i,*parts) for i,parts in enumerate(zip(packets["packets"],ext["rows"],
                                                         waves["rows"]["fixed"],strict=True)))
    require(len(jobs)==65 and 1<=args.workers<=4,"Size or worker count")
    args.workers = min(3,args.workers)
    with patch.object(shift,"ARMS",{"108":shift.ARMS["108"]}), \
            patch.multiple(shift.joint,LAST=shift.LAST,P=shift.P),patch.object(shift.design,"LAST",shift.LAST):
        rows = blind_map(predict,jobs,args)
    print("Packets",len(rows),"fit faults",[(x["band"],x["packet"],x["fit"]["faults"]) for x in rows if x["fit"]["faults"]])
    finish("backtest.json",src,args.write,rows=rows,design=shift.ARMS["108"],allowances={k:str(e) for k,e in EPS.items()},
           scope="Wave decisions from previously computed public-side fits on 208 and 210, before scoring these products.")


if __name__=="__main__":
    run(options(__doc__,("predict",)))
