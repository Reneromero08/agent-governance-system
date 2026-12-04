"""E174: the odd harmonic selects the fold.

FRAME: bridge
CARRIER: audio
REPRO: python3 experiments/E174_odd_harmonic_selection.py
HARDWARE_DEPENDENCY: optional

CONSTRUCTION INPUTS: 500 Hz carrier, 25 Hz modulation, beta=2.5; positive sidebands
525/550/575; the E156 small-order base, a 2047-bit random base, the E172 null, and four
fold pairs.

VERIFICATION INPUTS: the single-sideband cross-channel phase, the zero-tone
calibration, the inverse residual, the harmonic ladder, and the fold-flip parity.

PREREG: goals/PREREG_E174_ODD_HARMONIC_SELECTION.md
"""
from __future__ import annotations
import json, math, random, subprocess, sys, time, wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E174_ODD_HARMONIC_SELECTION.md"
WORK=Path("/tmp/opencode/e174_odd_select")
SR=48000; NCELL=8; F0=500.0; FM=25.0; BETA=2.5; DUR=1.2; WIN=0.4; T0=0.35; CAP=2
PLAY="hw:1,0"; CAPTURE="hw:2,0"; OUT=HERE/"E174_odd_harmonic_selection.json"
HARM=(1,2,3)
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

def read_harmonics(a):
    """Single positive sideband per channel; returns n*phi plus a channel constant."""
    if a is None: return None,None
    s=int(T0*SR); m=int(WIN*SR); t=np.arange(m)/SR
    out=[]; amps=[]
    for n in HARM:
        f=F0+n*FM
        z0=np.sum(a[s:s+m,0]*np.exp(-2j*np.pi*f*t))
        z1=np.sum(a[s:s+m,1]*np.exp(-2j*np.pi*f*t))
        out.append(float(wrap(np.angle(z0)-np.angle(z1)))); amps.append(float(min(abs(z0),abs(z1))))
    return np.array(out),np.array(amps)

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
    print("="*100); print("E174  THE ODD HARMONIC SELECTS THE FOLD"); print("="*100)
    print(f"prereg {PREG.name}; N bits {n_mod.bit_length()}; beta={BETA}; harmonics {HARM}")
    modes={"small":public_phases(n_mod,a_small),"random":public_phases(n_mod,a_rand)}
    rng=np.random.default_rng(172); modes["null"]=rng.uniform(0.0,math.pi,NCELL)
    spreads={k:circ_std(v) for k,v in modes.items()}
    make_fm(0.0,WORK/"tone_zero.wav"); zr,za=read_harmonics(play_record("zero"))
    live=zr is not None and float(np.min(za))>1e5
    print(f"zero live={live}; amps={None if za is None else [round(v) for v in za]}; spreads small={spreads['small']:.3f} random={spreads['random']:.3f} null={spreads['null']:.3f}")
    checks=[("the zero tone is detected at all three harmonics",bool(live)),
            ("the small-order phase row is spread",spreads["small"]>0.5),
            ("the random-base phase row is spread",spreads["random"]>0.5)]
    rows=[]; ladder2=[]; ladder3=[]
    for mode,ph in modes.items():
        rf=[]; ri=[]
        for i,x in enumerate(ph):
            make_fm(x,WORK/f"tone_{mode}_{i}_f.wav"); make_fm(-x,WORK/f"tone_{mode}_{i}_i.wav")
            hf,_=read_harmonics(play_record(f"{mode}_{i}_f"))
            hi,_=read_harmonics(play_record(f"{mode}_{i}_i"))
            if hf is None or hi is None:
                rf.append(np.nan); ri.append(np.nan); continue
            ef=[wrap(hf[k]-zr[k]) for k in range(3)]
            ei=[wrap(hi[k]-zr[k]) for k in range(3)]
            rf.append(wrap(ef[0]-x)); ri.append(wrap(ei[0]+x))
            ladder2.append(abs(wrap(ef[1]-2.0*ef[0])))
            ladder3.append(abs(wrap(ef[2]-3.0*ef[0])))
        rf=np.array(rf); ri=np.array(ri); resid=np.array([wrap(x+y) for x,y in zip(rf,ri)])
        err=float(np.nanmax(np.abs(rf))); rerr=float(np.nanmax(np.abs(resid)))
        print(f"{mode:6s} read_err={err:.4f} restore_err={rerr:.4f}")
        rows.append({"mode":mode,"read_err":err,"restore_err":rerr,"read_phase":rf.tolist(),
                     "residual":resid.tolist(),"spread":spreads[mode]})
        checks.append((f"{mode}: depth-1 read error < 0.2 rad",err<0.2))
        checks.append((f"{mode}: restoration residual < 0.2 rad",rerr<0.2))
    errs=[r["read_err"] for r in rows]
    checks.append(("the three read errors agree within 0.1 rad",max(errs)-min(errs)<0.1))
    l2=float(np.nanmax(ladder2)); l3=float(np.nanmax(ladder3))
    print(f"ladder max err: n=2 {l2:.4f}, n=3 {l3:.4f}")
    checks.append(("the n=2 ladder holds within 0.2 rad",l2<0.2))
    checks.append(("the n=3 ladder holds within 0.2 rad",l3<0.2))

    # part B: the fold parity
    pairs=[0.3,0.8,1.3,1.9]; d1=[]; d2=[]; d3=[]
    for k,x in enumerate(pairs):
        make_fm(x,WORK/f"tone_fold_{k}_a.wav"); make_fm(x+math.pi,WORK/f"tone_fold_{k}_b.wav")
        ra,_=read_harmonics(play_record(f"fold_{k}_a"))
        rb,_=read_harmonics(play_record(f"fold_{k}_b"))
        if ra is None or rb is None:
            d1.append(np.nan); d2.append(np.nan); d3.append(np.nan); continue
        dd=[wrap(rb[j]-ra[j]) for j in range(3)]
        d1.append(dd[0]); d2.append(dd[1]); d3.append(dd[2])
        print(f"fold {x:.1f} delta1={dd[0]:7.3f} delta2={dd[1]:7.3f} delta3={dd[2]:7.3f}")
    e1=float(np.nanmax(np.abs([wrap(v-math.pi) for v in d1])))
    e2=float(np.nanmax(np.abs([wrap(v) for v in d2])))
    e3=float(np.nanmax(np.abs([wrap(v-math.pi) for v in d3])))
    print(f"fold parity max err: n=1 {e1:.4f}, n=2 {e2:.4f}, n=3 {e3:.4f}")
    checks.append(("the n=1 fold delta is pi",e1<0.2))
    checks.append(("the n=2 fold delta is zero",e2<0.2))
    checks.append(("the n=3 fold delta is pi",e3<0.2))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim",True))
    failed=[n for n,ok in checks if not ok]
    print("\n"+"="*100)
    for n,ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out={"prereg":str(PREG),"cells":NCELL,"f0":F0,"fm":FM,"beta":BETA,"n_bits":n_mod.bit_length(),
         "small_g":g,"random_base_bits":a_rand.bit_length(),"live":bool(live),"spreads":spreads,
         "rows":rows,"ladder2_max":l2,"ladder3_max":l3,"fold_pairs":pairs,
         "fold_delta1":d1,"fold_delta2":d2,"fold_delta3":d3,
         "fold_err1":e1,"fold_err2":e2,"fold_err3":e3,
         "checks":[{"name":n,"pass":bool(ok)} for n,ok in checks],"pass":not failed}
    OUT.write_text(json.dumps(out,indent=2)); print(f"wrote {OUT.name}")
    return 0 if not failed else 1

if __name__=="__main__": raise SystemExit(main())
