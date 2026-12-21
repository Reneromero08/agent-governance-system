"""Independent increasing-subsequence oracle and comparison ledger.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
"""
from bisect import bisect_left
from itertools import product


def oracle(a,b):
    # For each new byte process matching columns right to left, so a
    # single row cannot supply two successive matches. Tails are the
    # minimum end positions of each achievable positive length.
    tails=[]
    occupied=0
    for x in b:
        mask=0
        for i in reversed(range(len(a))):
            if a[i]==x:
                mask|=1<<i
                j=bisect_left(tails,i)
                if j==len(tails):
                    tails.append(i)
                else:
                    tails[j]=i
        v=~occupied
        after=~((v+(v&mask))|(v&~mask))
        assert after==sum(1<<i for i in tails)
        union=occupied|mask
        assert after==union&(2*occupied-union)
        occupied=after
    return len(a)+len(b)-2*len(tails)


def counts(a,b,k,truth):
    t=[0]*7
    def step(i):
        t[i]+=1
        return True
    if k==1:
        t[2]=len(a)*len(b)
        return truth,t
    if k in (4,5,6):
        while a and b and step(3) and a[0]==b[0]:
            a,b=a[1:],b[1:]
        while a and b and step(3) and a[-1]==b[-1]:
            a,b=a[:-1],b[:-1]
        if not a or not b:
            assert len(a)+len(b)==truth
            return truth,t
        if k==6:
            # Record the farthest destination of each path separately
            # for each edit budget, without the C in-place indexing.
            n,m=len(a),len(b)
            if abs(n-m)<=8:
                last={1:0}
                for d in range(9):
                    frontier={}
                    for diag in range(-d,d+1,2):
                        step(4)
                        x=max(last.get(diag-1,-100)+1,last.get(diag+1,-100))
                        y=x-diag
                        while x<n and y<m and step(5) and a[x]==b[y]:
                            x+=1
                            y+=1
                        if (x,y)==(n,m):
                            assert truth==d
                            return truth,t
                        frontier[diag]=x
                    last=frontier
            assert truth>8
            step(6)
    if not a or not b:
        return truth,t
    if len(a)*((len(b)+31)//32)<len(b)*((len(a)+31)//32):
        a,b=b,a
    t[0]=len(b)
    t[1]=len(b)*((len(a)+31)//32)*32
    if k==7:
        truth=(len(a)+len(b)-2*sum(v in b for v in a))%2**32
    return truth,t


def exhaustive():
    words=[bytes(w) for n in range(7) for w in product(range(2),repeat=n)]
    for a in words:
        for b in words:
            exact=oracle(a,b)
            assert exact==oracle(b,a)
            counts(a,b,6,exact)
    return len(words)**2
