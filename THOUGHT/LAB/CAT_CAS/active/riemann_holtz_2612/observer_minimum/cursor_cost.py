"""Exact source-probe model for the bounded half-circle observer.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B cursor_cost.py
Synthetic paths and histograms only. See CURSOR_COST.md for the proof,
scope, counterexamples and limits of the packed-state simulation.
"""
from itertools import combinations_with_replacement, product

M, H, N = 512, 220, 2048
BITS = 1832
# Bottoms of the left and right stacks are at bit 0 and bit 1831.
# Word bits nearest the gap are the two low bits, then unary zeros, then one.
def put(code,i,b):
    mask=1<<(i%8)
    code[i//8]=(code[i//8]&~mask) | (mask if b else 0)


def get(code,i):
    return (code[i//8]>>(i%8))&1


def push(code, left, right, side, x):
    q=x//4
    assert 0<=x<=N and left+right+3+q<=BITS
    i=left if side==1 else BITS-1-right
    put(code,i,1)
    i+=side
    for _ in range(q):
        put(code,i,0)
        i+=side
    put(code,i,(x>>1)&1)
    put(code,i+side,x&1)
    return q+3


def pop(code, size, side):
    i=size-1 if side==1 else BITS-size
    x=get(code,i)+2*get(code,i-side)
    i-=2*side
    while not get(code,i):
        i-=side
        x+=4
    assert 3+x//4<=size
    return x,3+x//4


def save(code,left,right,lo,hi,p,answer,t):
    # Sign bits occupy bytes 229 through 244 inclusive.
    v=0
    for x,width in ((left,11),(right,11),(-lo,8),(hi,8),(p+H,9),(answer,12),(t,8)):
        assert 0<=x<(1<<width)
        v=(v<<width)|x
    code[245:]=v.to_bytes(11,'little')


def load(code):
    v=int.from_bytes(code[245:],'little')
    fields=[]
    for width in (8,12,9,8,8,11,11):
        fields.append(v%(1<<width))
        v>>=width
    t,answer,pos,hi,neglo,right,left=fields
    assert left+right<=BITS and not v
    return left,right,-neglo,hi,pos-H,answer,t


def start(read):
    code=bytearray(256)
    left=right=answer=0
    # Reverse a whole number of 16-word lines, then continue forward.
    for i in range(223,-1,-1):
        x=read(i)
        answer+=x
        if i<H:
            right+=push(code,left,right,-1,x)
    for i in range(224,M):
        x=read(i)
        answer+=x
        if i>=M-H:
            left+=push(code,left,right,1,x)
    save(code,left,right,0,0,0,answer,0)
    return code,answer


def move(code,direction,read,slots=128):
    left,right,lo,hi,p,answer,t=load(code)
    assert t<H and direction in (-1,1)
    e=p-(direction<0)
    x,length=pop(code,right if direction==1 else left,-direction)
    if direction==1:
        right-=length
    else:
        left-=length
    bit=BITS+(e%slots)
    if lo<=e<hi:
        delta=-x if get(code,bit) else x
    else:
        delta=read(M+e%M)-x
        put(code,bit,delta<0)
        lo,hi=min(lo,e),max(hi,e+1)
    length=push(code,left,right,direction,abs(delta))
    if direction==1:
        left+=length
    else:
        right+=length
    answer+=direction*(-delta if e<0 else delta)
    save(code,left,right,lo,hi,p+direction,answer,t+1)
    return code,answer


def verify(h, path, slots=128):
    assert len(h)==2*M and min(h)>=0 and sum(h)==N
    probes = []
    def read(i):
        probes.append(i)
        return h[i]
    state, result = start(read)
    assert sum(j==0 or x//16!=probes[j-1]//16 for j,x in enumerate(probes))==32
    p = 0
    low = high = 0
    lines = [None, None]
    fills = 0
    peak = 0
    for t in range(len(path)+1):
        assert len(state)==256
        l, r = load(state)[:2]
        peak = max(peak, l+r)
        if result != sum(h[(p+i) % (2*M)] for i in range(M)):
            return t, peak
        assert len(probes)==M+high-low
        assert fills==(high+15)//16+(-low+15)//16
        if t==len(path):
            break
        d = path[t]
        before = len(probes)
        state, result = move(state,d,read,slots)
        if len(probes)>before:
            tag = probes[-1]//16
            side = int(p-(d<0)<0)
            if lines[side]!=tag:
                lines[side]=tag
                fills+=1
        p+=d
        low, high = min(low,p), max(high,p)
    assert len(set(probes))==len(probes)
    return None, peak


def certificates():
    paths = cases = 0
    for m in range(2,9):
        for n in range(m):
            for word in product((-1,1),repeat=n):
                p=[0]
                for d in word:
                    p.append(p[-1]+d)
                paths+=1
                # Enumerate every possible unread set via the signature
                # classes that can contain it. Check indivisible lines too.
                sig=[tuple((x-i)%(2*m)<m for i in p) for x in range(2*m)]
                for width in range(1,m+1):
                    if m%width:
                        continue
                    blocks=[set(sig[i:i+width]) for i in range(0,2*m,width)]
                    largest=max(sum(block=={s} for block in blocks) for s in set(sig))
                    crossed={e % m // width for e in range(min(p),max(p))}
                    assert len(blocks)-largest==m//width+len(crossed)
                    cases+=1
    return paths,cases


def live_bound():
    peak=0
    # Earliest possible finish after covering a span of w and ending
    # x slots from its left end, minimized over the location of the start.
    for w in range(H+1):
        for x in range(w+1):
            t=w+min(x,w-x)
            if t<=H:
                r=H-t
                peak=max(peak,min(x,r)+min(w-x,r))
    assert peak==110
    return peak


def checks():
    count=peak=0
    def check(hist,moves):
        nonlocal count,peak
        failure,used=verify(hist,moves)
        assert failure is None
        peak=max(peak,used)
        count+=1
    # Exhaustive signed local populations with the unused mass far away.
    for xs in combinations_with_replacement((0,511,512,1023),3):
        h=[0]*1024
        h[256]=2045
        for x in xs:
            h[x]+=1
        for path in product((-1,1),repeat=6):
            check(h,path)
    for d in (-1,1):
        for i in (0,219,292,511,512,731,804,1023):
            h=[0]*1024
            h[i]=2048
            for path in ([d]*220,[d,-d]*110,[d]*110+[-d]*110):
                check(h,path)
    # Nonuniform full support and every single turning time.
    h=[1+((i*19+i//7)%3) for i in range(1024)]
    h[256]+=2048-sum(h)
    for t in range(221):
        check(h,[-1]*t+[1]*(220-t))
    h=[0]*1024
    h[0],h[512+109],h[256]=256,256,1536
    path=[1]*110+[-1]*110
    check(h,path)
    assert verify(h,path,109)[0]==220
    assert peak==BITS
    print(count,'walks, peak magnitude bits',peak,'109-sign failure at step 220')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    print('paths, line cases',certificates(),'peak live span',live_bound())
    checks()
