"""Preserve the registered trial and normalize exact raw baseline values at the comparison boundary.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import time
START = time.monotonic()
import datetime
import json
from pathlib import Path
import resource
import sys
import torch

import recoup_run as trial
from recoup_run import (bank,sha,check,freeze,path,TRIAL,PANELS,LEARNED,FIXED,FRAME)

CHOICE = '3385ff12965865a56d03d47e0ebcf83e0023a17db77d6c42a520af614e605389'
LEDGER = '49448f78e0a5dab02d6bfaab9dc0901c1904de10fba6b4ae2875d72190f8bb74'
PREFIX = 'ab0ec6c9f1cffdf8fc6c029f2d6801f5d9bfa463d3e44f3af78bc3d35254c291'
SIZE = 300672
ORIGINAL = trial.recipient


def compare_as_double(packet,learned,public):
    tapes = ORIGINAL(packet,learned,public)
    if not learned and FIXED[packet[0]] in ('raw','zraw'):
        # int64 / scalar produces float32. These Q16 integers have
        # magnitude <= 524288. Widening to double is exact. The
        # original judge viewed pairs of floats as one int64 each.
        for x in tapes:
            check(x.dtype==torch.float32 and torch.equal(x.double().float(),x),'raw dtype')
        return [x.double() for x in tapes]
    return tapes


class Continuation(bank.Archive):
    def __init__(self):
        super().__init__('replay')

    def capture(self,seed,*args):
        check(seed in (114090,115090,116090,117090),'no calibration allowed')
        disk = bank.mount()
        try:
            present = disk.get_slot('block'+str(seed),'origin') is not None
        finally:
            disk.close()
        check(present==(seed in (114090,115090)),'capture already drawn or missing')
        self.live = not present
        return super().capture(seed,*args)

    def slot(self,name,payload):
        disk = bank.mount()
        try:
            present = disk.get_slot('recoup',name) is not None
        finally:
            disk.close()
        new = name.startswith('analytic-recovery-116090-') or name in (
            'euler-recovery-114090-zraw','euler-recovery-114090-zdelta')
        check(present!=new,'unexpected message inventory '+name)
        self.live = new
        return super().slot(name,payload)


def check_prefix():
    check(sha(path('ledger').read_bytes())==LEDGER,'ledger')
    check(sha(path('choice').read_bytes())==CHOICE,'choices')
    check(sha(bank.FILE.read_bytes()[:SIZE])==PREFIX,'original generations')
    freeze('replay','ledger',dict(trial=TRIAL,seal=trial.seals()))


@torch.no_grad()
def finish():
    check(bank.FILE.stat().st_size==SIZE and not path('continuation').exists(),'already resumed')
    freeze('score','continuation',continuation())
    hist = json.loads(path('choice').read_bytes())
    disk = bank.mount()
    try:
        check(disk.generation==24,'unexpected generation')
        frames = {name:disk.get_slot('recoup',name) for name in LEARNED}
    finally:
        disk.close()
    for name,frame in frames.items():
        selected = hist['search'][name]
        check(sha(frame)==selected['frame'] and bank.receive(frame,FRAME)==selected['program'],
              'policy changed')
    archive = Continuation()
    panels = {}
    for name,seeds in PANELS.items():
        p = trial.evaluate(name,seeds,archive,frames)
        panels[name] = p
        print(name,p['unpaid'],p['bytes'],p['signal'],p['capability'],flush=True)
    check_prefix()
    result = dict(history=hist,choice_sha256=CHOICE,panels=panels,archive=sha(bank.FILE.read_bytes()))
    freeze('score','records',result)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    before = datetime.datetime(2026,12,26,3,50,25,tzinfo=datetime.timezone.utc)
    elapsed = (datetime.datetime.now(datetime.timezone.utc)-before).total_seconds()
    costs = dict(seconds=round(elapsed,4),continuation_wall=round(time.monotonic()-START,4),
                 continuation_cpu=round(usage.ru_utime+usage.ru_stime,4),
                 peak=round(usage.ru_maxrss/1024,3),bank_bytes=bank.FILE.stat().st_size,
                 note='Elapsed includes interruption from before launch. Peak RSS covers continuation only. Original peak unknown.')
    freeze('score','cost',costs)
    freeze('score','gate',trial.registry(result,costs))
    print(costs)


def continuation():
    return dict(trial=TRIAL,ledger=LEDGER,choices=CHOICE,bytes=SIZE,prior_sha256=PREFIX,
                runner=sha(Path(__file__).read_bytes()),command=sha((bank.HERE/'audit_recoup.sh').read_bytes()),
                issue='Raw transport was decoded as 10 float32 values viewed as 5 int64. Widen raw and zraw results at comparison only. No change to messages, labels or selection.')


if __name__=='__main__':
    check_prefix()
    trial.recipient = compare_as_double
    if sys.argv[1]=='finish':
        finish()
    else:
        check(sys.argv[1]=='replay','mode')
        freeze('replay','continuation',continuation())
        trial.run('replay')
