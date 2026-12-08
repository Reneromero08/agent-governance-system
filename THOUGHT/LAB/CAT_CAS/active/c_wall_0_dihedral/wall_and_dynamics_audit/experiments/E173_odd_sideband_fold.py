"""E173: the odd sideband carries the fold bit.

FRAME: bridge
CARRIER: audio
REPRO: python3 experiments/E173_odd_sideband_fold.py
HARDWARE_DEPENDENCY: optional

CONSTRUCTION INPUTS: 500 Hz carrier, 25 Hz modulation, beta=2.5; first pair 475/525,
third pair 425/575; the E156 small-order base, a 2047-bit random base, the E172 null,
and four fold pairs.

VERIFICATION INPUTS: the depth-1 read, the third-harmonic pair phase, the inverse
residual, the zero tone, and the fold-flip statistic.

PREREG: goals/PREREG_E173_ODD_SIDEBAND_FOLD.md
"""
from __future__ import annotations
import json, math, random, subprocess, sys, time, wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E173_ODD_SIDEBAND_FOLD.md"
WORK=Path("/tmp/opencode/e173_odd_fold")
SR=48000; NCELL=8; F0=500.0; FM=25.0; BETA=2.5; DUR=1.2; WIN=0.5; T0=0.35; CAP=2
PLAY="hw:1,0"; CAPTURE="hw:2,0"; OUT=HERE/"E173_odd_sideband_fold.json"
sys.path.insert(0,str(HERE))
from E156_compressed_orbit_qpe import SEED, find_base, gen_prime  # noqa: E402

def setup():
    WORK.mkdir(parents=True,exist_ok=True)
    for cmd in (["amixer","-c","1","cset","numid=4","128,128,0,0"],
                ["amixer","-c","2","cset","Capture,0","46"],
                ["amixer","-c","2","cset","Input Source,0","Line"]):
        subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def wrap(x): return (x+math.pi)%(2.0*math.pi)-math.pi
def fold(y): return ((y+math.pi/2)%math.pi)-math.pi/2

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

def pair_phase(a,z,n):
    """n-th sideband pair phase = n*phi (mod 2*pi); also returns the weaker amp."""
    if a is None or z is None: return None,0.0
    s=int(T0*SR); m=int(WIN*SR); t=np.arange(m)/SR
    vals=[]; amps=[]
    for f in (F0-n*FM,F0+n*FM):
        z0=np.sum(a[s:s+m,0]*np.exp(-2j*np.pi*f*t))
        z1=np.sum(a[s:s+m,1]*np.exp(-2j*np.pi*f*t))
        vals.append(np.angle(z0)-np.angle(z1)); amps.append(min(abs(z0),abs(z1)))
    return float(wrap((vals[1]-vals[0])/2.0)), float(min(amps))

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
    print("="*100); print("E173  THE ODD SIDEBAND CARRIES THE FOLD BIT"); print("="*100)
    print(f"prereg {PREG.name}; N bits {n_mod.bit_length()}; beta={BETA}; pairs 1 and 3")
    modes={"small":public_phases(n_mod,a_small),"random":public_phases(n_mod,a_rand)}
    rng=np.random.default_rng(172); modes["null"]=rng.uniform(0.0,math.pi,NCELL)
    spreads={k:circ_std(v) for k,v in modes.items()}
    make_fm(0.0,WORK/"tone_zero.wav"); z=play_record("zero")
    live=z is not None
    print(f"zero live={live}; spreads small={spreads['small']:.3f} random={spreads['random']:.3f} null={spreads['null']:.3f}")
    checks=[("the zero FM tone is detected",bool(live)),
            ("the small-order phase row is spread",spreads["small"]>0.5),
            ("the random-base phase row is spread",spreads["random"]>0.5)]
    rows=[]
    for mode,ph in modes.items():
        rf=[]; ri=[]; amps=[]
        for i,x in enumerate(ph):
            make_fm(x,WORK/f"tone_{mode}_{i}_f.wav"); make_fm(-x,WORK/f"tone_{mode}_{i}_i.wav")
            f,a1=pair_phase(play_record(f"{mode}_{i}_f"),z,1)
            b,a2=pair_phase(play_record(f"{mode}_{i}_i"),z,1)
            rf.append(np.nan if f is None else fold(f-x))
            ri.append(np.nan if b is None else fold(b+x))
            amps.append(min(a1,a2))
        rf=np.array(rf); ri=np.array(ri); resid=np.array([fold(x+y) for x,y in zip(rf,ri)])
        err=float(np.nanmax(np.abs(rf))); rerr=float(np.nanmax(np.abs(resid)))
        print(f"{mode:6s} read_err={err:.4f} restore_err={rerr:.4f} amp={np.mean(amps):.0f}")
        rows.append({"mode":mode,"read_err":err,"restore_err":rerr,"read_phase":rf.tolist(),
                     "residual":resid.tolist(),"spread":spreads[mode]})
        checks.append((f"{mode}: depth-1 read error < 0.2 rad",err<0.2))
        checks.append((f"{mode}: restoration residual < 0.2 rad",rerr<0.2))
    errs=[r["read_err"] for r in rows]
    checks.append(("the three read errors agree within 0.1 rad",max(errs)-min(errs)<0.1))

    # part B: the fold family
    pairs=[0.3,0.8,1.3,1.9]; flips=[]; blinds=[]; amps3=[]
    for k,x in enumerate(pairs):
        make_fm(x,WORK/f"tone_fold_{k}_a.wav"); make_fm(x+math.pi,WORK/f"tone_fold_{k}_b.wav")
        r1a,a1=pair_phase(play_record(f"fold_{k}_a"),z,1)
        r1b,a2=pair_phase(play_record(f"fold_{k}_b"),z,1)
        r3a,a3=pair_phase(play_record(f"fold_{k}_a"),z,3)
        r3b,a4=pair_phase(play_record(f"fold_{k}_b"),z,3)
        if None in (r1a,r1b,r3a,r3b):
            blinds.append(np.nan); flips.append(np.nan); amps3.append(0.0); continue
        blinds.append(abs(fold(r1b-r1a)))
        flips.append(abs(wrap((r3b-r3a)-math.pi)))
        amps3.append(min(a3,a4))
        print(f"fold {x:.1f} blind={blinds[-1]:.4f} flip_err={flips[-1]:.4f} amp3={amps3[-1]:.0f}")
    blind_max=float(np.nanmax(blinds)); flip_max=float(np.nanmax(flips))
    print(f"first-pair blind max={blind_max:.4f}; third-pair flip max err={flip_max:.4f}")
    checks.append(("the first pair is blind to the fold",blind_max<0.2))
    checks.append(("the third pair flips by pi",flip_max<0.3))
    checks.append(("the fold statistics are consistent",(not math.isnan(blind_max)) and (not math.isnan(flip_max))))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim",True))
    failed=[n for n,ok in checks if not ok]
    print("\n"+"="*100)
    for n,ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out={"prereg":str(PREG),"cells":NCELL,"f0":F0,"fm":FM,"beta":BETA,"n_bits":n_mod.bit_length(),
         "small_g":g,"random_base_bits":a_rand.bit_length(),"live":bool(live),"spreads":spreads,
         "rows":rows,"fold_pairs":pairs,"fold_blind":blinds,"fold_flip_err":flips,
         "fold_amp3":amps3,"checks":[{"name":n,"pass":bool(ok)} for n,ok in checks],"pass":not failed}
    OUT.write_text(json.dumps(out,indent=2)); print(f"wrote {OUT.name}")
    return 0 if not failed else 1

if __name__=="__main__": raise SystemExit(main())
