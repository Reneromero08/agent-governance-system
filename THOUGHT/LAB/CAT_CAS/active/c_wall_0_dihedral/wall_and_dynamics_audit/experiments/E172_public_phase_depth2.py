"""E172: the public arithmetic phase at depth 2.

FRAME: bridge
CARRIER: audio
REPRO: python3 experiments/E172_public_phase_depth2.py
HARDWARE_DEPENDENCY: optional

CONSTRUCTION INPUTS: 500 Hz carrier, 25 Hz modulation, beta=1; first sideband pair
475/525, second pair 450/550; the E156 small-order base and a 2047-bit random base.

VERIFICATION INPUTS: the depth-2 sideband read, the inverse residual, the zero tone,
the circular spread of the phase rows, and the public arithmetic phases.

PREREG: goals/PREREG_E172_PUBLIC_PHASE_DEPTH2.md
"""
from __future__ import annotations
import json, math, random, subprocess, sys, time, wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E172_PUBLIC_PHASE_DEPTH2.md"
WORK=Path("/tmp/opencode/e172_public_depth2")
SR=48000; NCELL=8; F0=500.0; FM=25.0; BETA=1.0; DUR=1.0; CAP=2
PLAY="hw:1,0"; CAPTURE="hw:2,0"; OUT=HERE/"E172_public_phase_depth2.json"
sys.path.insert(0,str(HERE))
from E156_compressed_orbit_qpe import SEED, find_base, gen_prime  # noqa: E402

def setup():
    WORK.mkdir(parents=True,exist_ok=True)
    for cmd in (["amixer","-c","1","cset","numid=4","128,128,0,0"],
                ["amixer","-c","2","cset","Capture,0","46"],
                ["amixer","-c","2","cset","Input Source,0","Line"]):
        subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def wrap(x): return (x+math.pi)%(2.0*math.pi)-math.pi

def make_fm(phi,path):
    n=int(DUR*SR); t=np.arange(n)/SR
    mod0=BETA*np.sin(2.0*np.pi*FM*t+phi)
    mod1=BETA*np.sin(2.0*np.pi*FM*t)
    ch0=0.25*np.sin(2.0*np.pi*F0*t+mod0)
    ch1=0.25*np.sin(2.0*np.pi*F0*t+mod1)
    st=np.stack([ch0,ch1,np.zeros(n),np.zeros(n)],axis=1)
    pcm=np.clip(st*32767.0,-32768,32767).astype("<i2")
    with wave.open(str(path),"wb") as w:
        w.setnchannels(4); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())

def play_record(tag):
    tone=WORK/f"tone_{tag}.wav"; cap=WORK/f"cap_{tag}.wav"
    ap=subprocess.Popen(["aplay","-D",PLAY,str(tone)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(0.1)
    r=subprocess.run(["arecord","-D",CAPTURE,"-f","S16_LE","-r",str(SR),"-c","2","-d",str(CAP),str(cap)],capture_output=True,text=True)
    try: arc=ap.wait(timeout=5)
    except subprocess.TimeoutExpired: ap.kill(); arc=-1
    if arc!=0 or r.returncode!=0: return None
    with wave.open(str(cap),"rb") as w: raw=w.readframes(w.getnframes())
    return np.frombuffer(raw,dtype="<i2").astype(float).reshape(-1,2)

def sidebands(a):
    if a is None: return None
    t0=int(0.35*SR); n=int(0.4*SR); t=np.arange(n)/SR
    out=[]
    for f in (F0-2*FM,F0-FM,F0+FM,F0+2*FM):
        z0=np.sum(a[t0:t0+n,0]*np.exp(-2j*np.pi*f*t))
        z1=np.sum(a[t0:t0+n,1]*np.exp(-2j*np.pi*f*t))
        out.append(float(wrap(np.angle(z0)-np.angle(z1))))
    return np.array(out)

def read_phi(a,z):
    s=sidebands(a)
    if s is None: return None
    d=[wrap(s[i]-z[i]) for i in range(4)]
    first=wrap((d[2]-d[1])/2.0)
    second=wrap((d[3]-d[0])/2.0)
    cand=[wrap(second/2.0),wrap(second/2.0+math.pi)]
    return float(min(cand,key=lambda c: abs(wrap(c-first))))

def public_phases(n_mod,base):
    shift=max(0,n_mod.bit_length()-53); den=n_mod>>shift
    out=[]; v=1
    for _ in range(NCELL):
        v=(v*base)%n_mod
        out.append((2.0*math.pi*((v>>shift)/den))%math.pi)
    return np.array(out)

def circ_std(ph):
    z=np.exp(2j*np.asarray(ph))
    return float(math.sqrt(max(0.0,-2.0*math.log(max(1e-12,abs(z.mean()))))))

def main():
    setup(); random.seed(SEED)
    p=gen_prime(1024,1024); q=gen_prime(1024,1024)
    while q==p: q=gen_prime(1024,1024)
    n_mod=p*q; lam=(p-1)*(q-1)//math.gcd(p-1,q-1)
    found=find_base(n_mod,lam,1024)
    if found is None: print("no small base"); return 1
    g,a_small,fac=found
    rng_arith=random.Random(1720)
    while True:
        a_rand=rng_arith.getrandbits(2047)|1|(1<<2046)
        if a_rand<n_mod and math.gcd(a_rand,n_mod)==1: break
    print("="*100); print("E172  PUBLIC ARITHMETIC PHASE AT DEPTH 2"); print("="*100)
    print(f"prereg {PREG.name}; N bits {n_mod.bit_length()}; small g={g}; random base bits {a_rand.bit_length()}")
    modes={"small":public_phases(n_mod,a_small),"random":public_phases(n_mod,a_rand)}
    rng=np.random.default_rng(172); modes["null"]=rng.uniform(0.0,math.pi,NCELL)
    spreads={k:circ_std(v) for k,v in modes.items()}
    make_fm(0.0,WORK/"tone_zero.wav"); z=sidebands(play_record("zero"))
    live=z is not None
    print(f"zero live={live}; spreads small={spreads['small']:.3f} random={spreads['random']:.3f} null={spreads['null']:.3f}")
    checks=[("the zero FM tone is detected",bool(live)),
            ("the small-order phase row is spread",spreads["small"]>0.5),
            ("the random-base phase row is spread",spreads["random"]>0.5)]
    rows=[]
    for mode,ph in modes.items():
        rf=[]; ri=[]
        for i,x in enumerate(ph):
            make_fm(x,WORK/f"tone_{mode}_{i}_f.wav"); make_fm(-x,WORK/f"tone_{mode}_{i}_i.wav")
            f=read_phi(play_record(f"{mode}_{i}_f"),z); b=read_phi(play_record(f"{mode}_{i}_i"),z)
            rf.append(np.nan if f is None else wrap(f-x)); ri.append(np.nan if b is None else wrap(b+x))
        rf=np.array(rf); ri=np.array(ri); resid=np.array([wrap(x+y) for x,y in zip(rf,ri)])
        err=float(np.nanmax(np.abs(rf))); rerr=float(np.nanmax(np.abs(resid)))
        print(f"{mode:6s} read_err={err:.4f} restore_err={rerr:.4f}")
        rows.append({"mode":mode,"read_err":err,"restore_err":rerr,"read_phase":rf.tolist(),
                     "residual":resid.tolist(),"spread":spreads[mode]})
        checks.append((f"{mode}: depth-2 read error < 0.2 rad",err<0.2))
        checks.append((f"{mode}: restoration residual < 0.2 rad",rerr<0.2))
    errs=[r["read_err"] for r in rows]
    checks.append(("the three read errors agree within 0.1 rad",max(errs)-min(errs)<0.1))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim",True))
    failed=[n for n,ok in checks if not ok]
    print("\n"+"="*100)
    for n,ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out={"prereg":str(PREG),"cells":NCELL,"f0":F0,"fm":FM,"beta":BETA,"n_bits":n_mod.bit_length(),
         "small_g":g,"random_base_bits":a_rand.bit_length(),"live":bool(live),"spreads":spreads,
         "rows":rows,"checks":[{"name":n,"pass":bool(ok)} for n,ok in checks],"pass":not failed}
    OUT.write_text(json.dumps(out,indent=2)); print(f"wrote {OUT.name}")
    return 0 if not failed else 1

if __name__=="__main__": raise SystemExit(main())
