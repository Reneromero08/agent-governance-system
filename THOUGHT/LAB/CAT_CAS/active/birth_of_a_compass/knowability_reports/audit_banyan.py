"""Falsification harness. No shape or depth labels go to the controller.

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_banyan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile an obstruction into a new experiment and bound necessary adaptive depth
BRANCH_STATUS: OPEN
OFF_MOONSHOT: operator theory and finite projection checks only, no language or hardware claim
"""
from fractions import Fraction as F
from math import isqrt
from time import process_time,monotonic
import sys
import numpy as np
from numpy.linalg import norm
import torch

from audit_graft import ROOT,digest,pack,envelope,transition,open_record,seal
from banyan import operate,induce
from sorrel_port import Port,verify

KIND = 'compass.banyan.v1'
PINS = {'banyan.py':'a58a919ed1ee5a8dd90f5b25987eb8fec2e0b701f6738364f7ebcf8b196a11e6',
        'BANYAN_THEORY.md':'735420b9de43de774e72e2e0deb4108f334c13467f73681470ab26de8931c20b',
        'thimble.py':'8ad9e63fe8bd8ea5ade34ef08c8b23ef7168dad02a7c11a7e39cebc2ce75d92c',
        'audit_thimble.py':'5bec0908a04f9fb43b545b3441c4f3beb952fc51591e21ca1349acbcc0b079fa',
        'sorrel_port.py':'67ae7682715d75574cc6e85e538350074a75d79119d30e6bbbd499c2c7faa7f6'}


def rational(d):
    assert isqrt(d)**2==d
    b = np.full(d,F(1,isqrt(d)))
    delta = -b
    delta[0] += 1
    eye = np.eye(d,dtype=int).astype(object)
    u = eye-2*np.outer(delta,delta)/(delta@delta)
    assert np.array_equal(u[:,0],b) and np.array_equal(u.T@u,eye)
    return u


def chain(u,r):
    # Columns of u are the hidden score axes.
    d = len(u)
    return (np.eye(d,dtype=int) - (1-F(1,2*d) if u.dtype==object else 1-1/(2*d))
            *np.outer(u[:,0],u[:,0])-u[:,1:r+1]@u[:,:r].T)


def eq(x,y):
    assert np.array_equal(x,y)


def exact(rule,d,r,u):
    b = u[:,0]
    c = 2*d
    a = chain(u,r)
    extra = chain(u,r+1)
    # R=[I,0]. Keep the full actuation vector.
    def pull(v):
        return np.concatenate((a.T@v,np.full(d,F(0))))
    def push(x):
        return a@x[:d]
    cmd,rows = operate(rule,b,pull,push,True)
    assert len(rows)==r+1
    eq(cmd[:d],c*u[:,:r+1].sum(axis=1))
    eq(push(cmd),b)
    assert cmd@cmd==c*c*(r+1)
    # Minimum norm by the response-span identity. A free actuator given
    # these public coordinates could have supplied cmd without any calls.
    earlier = []
    for j,row in enumerate(rows):
        p = b+u[:,1:j+1].sum(axis=1)*F(1,c)
        assert min(p)>0 and p@b==1
        eq(row['v'],p)
        eq(row['x'][:d],u[:,j]*F(1,c))
        eq(row['w'][:d],extra.T@p)
        if j<r:
            eq(row['y'],extra@row['x'][:d])
        else:
            assert np.any(row['y']!=extra@row['x'][:d])
        assert all(p@y==0 for y in earlier)
        earlier.append(row['y'])
    # The optimum certificate. Its normalized response gradient is
    # parallel to the successful edit, and all coefficients are positive.
    dual = c*c*(r+1)*b+c*(u[:,1:r+1]@np.arange(r,0,-1))
    assert min(dual)>0
    eq(a.T@dual,cmd[:d])
    # Direct rival: b, then normalized residual of each new response
    # against the previous pull directions. No coefficients to learn.
    rival = b
    axes = []
    for j in range(r+1):
        eq(rival,u[:,j])
        w = pull(rival)
        for axis in axes:
            w[:d] -= (w[:d]@axis)*axis
        axes.append(rival)
        # Use only the previously reconstructed axes, already checked
        # equal to u above. The first pull has length 1/c.
        x = w*c if j==0 else w
        y = push(x)
        for axis in axes:
            y -= (y@axis)*axis
        rival = -y
    assert not np.any(rival)
    # A free actuator is stronger. With R=[I,0], a basis of edits
    # recovers every column in a single batch even without a label.
    free = np.array([push(x) for x in np.eye(2*d,dtype=int)[:d]]).T
    eq(free,a)
    return [d,r,len(rows),str(cmd@cmd),str(min(dual))]


def native_run(rule,st,target,depth):
    start = st.calls.copy()
    try:
        edit,ledger = operate(rule,target,st.pull,st.push)
    except (ArithmeticError,AssertionError) as exc:
        return dict(depth=depth,passed=False,reason=type(exc).__name__+str(exc))
    paid = [b-a for a,b in zip(start,st.calls,strict=True)]
    assert paid==[len(ledger)]*2
    # Cold recompilation uses only the saved answers.
    it,jt = iter(ledger),iter(ledger)
    def pull(v):
        row = next(it)
        eq(row['v'],v)
        return row['w']
    def push(x):
        row = next(jt)
        eq(row['x'],x)
        return row['y']
    cold,steps = operate(rule,target,pull,push)
    eq(cold,edit)
    assert len(steps)==len(ledger)
    # Independent full-coordinate reference, queried after the choice.
    a = st.full()
    opt = np.linalg.lstsq(a,target,rcond=None)[0]
    err = float(norm(st.push(edit)-target))
    distance = float(norm(opt-edit)/norm(opt))
    margin = float(st.push(edit/norm(edit)).min())
    gap = None
    ok = err<=1e-7 and distance<=1e-6
    if depth is not None:
        top = 1/(2*len(target)*np.sqrt((depth+1)*len(target)))
        gap = float(abs(margin/top-1))
        ok = ok and len(ledger)==depth+1 and gap<=1e-6
    # Reconstruct the proposed questions using orthogonal projection
    # directly, and audit the actual pre-correction pull innovations.
    angles,leaks = [],[]
    for j,r in enumerate(ledger):
        Y = np.array([old['y'] for old in ledger[:j]]).reshape(j,len(target)).T
        z = target-Y@np.linalg.lstsq(Y,target,rcond=None)[0] if j else target
        angles.append(float(norm(z/(z@target)-r['v'])/norm(r['v'])))
        leaks.append(max([abs(float(r['w']@a['x']))/norm(r['w']) for a in ledger[:j]]+[0.]))
        assert norm(a.T@r['v']-r['w'])<1e-8*max(1,norm(r['w']))
    return dict(depth=depth,paid=paid,error=err,distance=distance,margin=margin,gap=gap,
                angles=max(angles),leak=max(leaks),passed=bool(ok),
                logs=[{k:v.tolist() for k,v in r.items()} for r in ledger],edit=edit.tolist())


def station(rule,seed,new):
    d = 32
    st = Port(d,seed,new)
    b = np.ones(d)/np.sqrt(d)
    tests = []
    if seed%2==0:
        g = np.random.default_rng(seed)
        u = np.linalg.qr(np.column_stack((b,g.normal(size=(d,d-1)))))[0]
        u[:,0] *= np.sign(u[0,0])
        rows = np.linalg.qr(g.normal(size=(2*d,d)))[0].T
        for r in (0,1,3,6,9):
            a = chain(u,r)@rows
            with st.changed(a):
                err = float(norm(st.full()-a)/norm(a))
                result = native_run(rule,st,b,r)
            result.update(matrix=err,passed=bool(result['passed'] and err<1e-8))
            tests.append(result)
    else:
        tests.append(native_run(rule,st,b,None))
    assert st.stamp()==st.hash
    print(seed,st.calls,[(t['depth'],t['passed'],t.get('error')) for t in tests],flush=True)
    return dict(seed=seed,hash=st.hash,calls=st.calls,tests=tests)


@torch.no_grad()
def main(mode):
    assert __debug__ and mode in ('learn','test','check')
    start,wall = process_time(),monotonic()
    def clock():
        assert process_time()-start<900
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    verify()
    for name,h in PINS.items():
        assert digest((ROOT/name).read_bytes())==h
    if mode!='test':
        rule = induce()
        raw = envelope(KIND,rule,[transition({},rule,'contract',0)],'before falsification')
        seal('banyan.holo',raw,mode=='learn')
        print(rule,flush=True)
        clock()
        if mode=='learn':
            return
    else:
        raw = (ROOT/'banyan.holo').read_bytes()
    rule = open_record(raw,digest(raw),KIND)
    checks = []
    for d in (9,16,25,36):
        u = rational(d)
        for r in range((d-3)//3+1):
            clock()
            checks.append(exact(rule,d,r,u))
        print(d,checks[-1],flush=True)
    seal('banyan_exact.json',pack(checks)+b'\n',mode=='test')
    path = ROOT/'banyan_native.jsonl'
    with path.open('xb' if mode=='test' else 'rb',buffering=0 if mode=='test' else -1) as fp:
        for seed in (87400,87401,87500,87501):
            clock()
            data = pack(station(rule,seed,seed>=87500))+b'\n'
            if mode=='test':
                assert fp.write(data)==len(data)
            else:
                assert fp.readline()==data
        if mode=='check':
            assert fp.read()==b''
    clock()
    print('native hash',digest(path.read_bytes()),'cpu',process_time()-start,'elapsed',monotonic()-wall)


if __name__=='__main__':
    main(sys.argv[1])
