"""Separate a controller from the hidden installation, committing its orders before each reply.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct competing predictors of a changing source from paid observations and use them to choose a search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-tap problems with one hidden response per search and a supplied forecasting grammar
"""
import json
import subprocess
import sys

from apparatus import HERE,check


class Session:
    def __init__(self,mode,*args):
        self.proc = subprocess.Popen([sys.executable,"-s","-B",str(HERE/"link.py"),mode,*map(str,args)],
                    cwd=HERE,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.tx,self.rx = self.proc.stdin,self.proc.stdout

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.tx.close()
        self.rx.close()
        rc = self.proc.wait()
        if not exc[0]:
            check(rc==0,"Reader stopped")

    def pay(self,rows,sizes):
        pos = 0
        for n in sizes:
            acts = self.rx.read(n)
            check(len(acts)==n and max(acts)<65,"Missing commitment")
            self.tx.write(bytes((rows[pos+i]>>a)&1 for i,a in enumerate(acts)))
            self.tx.flush()
            pos += n
        return pos

    def concurrent(self,rows,n):
        log = bytearray()
        for row in rows:
            orders = self.rx.read(n)
            check(len(orders)==n and max(orders)<65,"Bad order")
            replies = bytes((row>>a)&1 for a in orders)
            self.tx.write(replies)
            self.tx.flush()
            log.extend(orders)
            log.extend(replies)
        return bytes(log)

    def finish(self):
        payload = self.rx.readline()
        check(payload.endswith(b"\n"),"Missing result")
        return json.loads(payload)


def ask(orders):
    n = len(orders)
    sys.stdout.buffer.write(bytes(orders))
    sys.stdout.buffer.flush()
    bits = sys.stdin.buffer.read(n)
    check(len(bits)==n and set(bits)<={0,1},"Unexpected response")
    return bits


def send(data):
    sys.stdout.buffer.write(json.dumps(data,separators=(",",":"),sort_keys=True,
                                      allow_nan=False).encode()+b"\n")
    sys.stdout.buffer.flush()


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="learning":
        from buy import learn
        send(learn([ask]*int(sys.argv[2])))
    elif mode=="using":
        from choose_search import use
        for _ in range(int(sys.argv[2])):
            send(use(ask,json.loads(sys.argv[3])))
    else:
        raise ValueError("Unknown mode")
