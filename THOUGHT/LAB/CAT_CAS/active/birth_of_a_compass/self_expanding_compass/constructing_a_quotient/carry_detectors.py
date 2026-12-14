"""Transport the learned law through anonymous fresh detector banks and freeze the full family before logical readout.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
import sys

from inputs import HERE,UNSEEN
from learn_period import check,decode,digest,extension,open_record,package,recover,save,sparse
from families import Family,encode,unpack,unpacked,predict

KIND = "compass.detector_family.v1"
SOURCES = ("instrument.py","families.py","carry_detectors.py","inputs.py")


def seal(body):
    return package(KIND,body,"carry_entire_kernel_and_predictions")


def main(mode,pin):
    check(mode in ("check","record"),"Bad command")
    w = recover(pin)
    h,period = decode(w)
    view = extension(h)
    rows = []
    for i,key in enumerate(UNSEEN):
        width,bank = sparse(key)
        compressed = encode(bank)
        cols = unpack(compressed,width)
        check(cols==unpacked(bank),"Column round trip")
        live = Family(cols,period)
        row = dict(key=list(key),width=width,columns=compressed,probes=len(cols),family=live.receipt(),
                   tests=list(predict(live,819177+i)))
        print(key,len(cols),width,len(live.free),len(compressed)//2,flush=True)
        rows.append(row)
    body = dict(parent=pin,view=view,period=period,rows=rows,
                sources={k:digest((HERE/k).read_bytes()) for k in SOURCES})
    raw = seal(body)
    check(open_record(raw,digest(raw),KIND)==body,"Broken family")
    save("detectors.holo",raw,mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
