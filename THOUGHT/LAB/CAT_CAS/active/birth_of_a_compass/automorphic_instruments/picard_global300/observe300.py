"""Blind scalar cost instrument. The learner never receives the frame key.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
from itertools import combinations
from scipy.linalg import qr,svd,lstsq
from scan300 import np,locate,kernel,Odd,check


def pack(x):
    return [x.real.tolist(),x.imag.tolist()]


def random_frame(rng,n,kind):
    if kind==0:
        return np.eye(n)
    z=rng.normal(size=(n,n))
    if kind==2:
        z=z+1j*rng.normal(size=z.shape)
    return qr(z)[0]


def naive_line(M,idx):
    scale=np.linalg.norm(M,axis=0)
    z=(svd(M/scale,full_matrices=False)[2][-1]/scale)[idx]
    return np.outer(z,z)/np.dot(z,z)


def instrument(M,idx,kind,rng):
    U=random_frame(rng,3,kind)
    T=M[:,idx]@U
    N=np.delete(M,idx,axis=1)
    N=N/np.linalg.norm(N,axis=0)
    N=N@random_frame(rng,N.shape[1],kind)
    Q,R=qr(N,mode="economic")
    check(min(abs(np.diag(R)))>1e-12,"nuisance rank")
    B=T-Q@(Q.conj().T@T)
    eye=np.eye(3)
    probes=[*eye]+[eye[i]+phase*eye[j] for phase in (1,1j) for i,j in combinations(range(3),2)]
    train=[float(np.linalg.norm(B@v)**2) for v in probes]
    # Independent least-squares answers for the twelve hidden challenges.
    V=rng.normal(size=(3,12))+1j*rng.normal(size=(3,12))
    V/=np.linalg.norm(V,axis=0)
    x,_,rank,_=lstsq(N,-T@V,cond=1e-13,lapack_driver="gelsy")
    check(rank==N.shape[1],"challenge rank")
    hold=np.linalg.norm(T@V+N@x,axis=0)**2
    return train,dict(U=pack(U),V=pack(V),hold=hold.tolist(),kind=kind)


def run():
    scan=locate(False)
    packet=[]
    cases=[]
    rng=np.random.default_rng(300730)
    for loc in scan["free"]:
        if not loc["accepted"]:
            continue
        k=kernel(loc["r"])
        fits=[]
        for m,q in [(27,59),(29,64)]:
            wave=Odd(m,k,None)
            modes=list(zip(wave.u,wave.v))
            idx=[modes.index(t) for t in [(2,1),(3,2),(4,1)]]
            M=wave.constraints(q,(.499,.555,.632))
            raw=np.linalg.svd(M[:,idx],full_matrices=False)[2][-1]
            keys=[]
            for kind in range(3):
                data,key=instrument(M,idx,kind,rng)
                key["index"]=len(packet)
                packet.append(data)
                keys.append(key)
            fits.append(dict(keys=keys,direct=naive_line(M,idx).tolist(),
                raw=np.outer(raw,raw).tolist()))
        cases.append(dict(r=loc["r"],direct=loc["direct"],fits=fits))
        print(loc["r"],"measured",flush=True)
    order=rng.permutation(len(packet))
    reverse=np.argsort(order)
    for case in cases:
        for f in case["fits"]:
            for key in f["keys"]:
                key["index"]=int(reverse[key["index"]])
    return dict(scan=scan,rows=cases,packet=[packet[i] for i in order])
