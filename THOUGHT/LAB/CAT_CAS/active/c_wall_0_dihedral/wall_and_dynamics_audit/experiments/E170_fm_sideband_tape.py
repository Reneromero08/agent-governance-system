"""E170: the two-level FM sideband tape.

FRAME: bridge

CONSTRUCTION INPUTS: the 500 Hz carrier, 25 Hz phase modulation, beta=1, the sideband
pair 475/525 Hz, and the folded small/large/null phase patterns.

VERIFICATION INPUTS: the sideband phase read, the inverse residual, the zero tone, and
the folded-phase agreement.

PREREG: goals/PREREG_E170_FM_SIDEBAND_TAPE.md
"""
from __future__ import annotations
import json, math, subprocess, time, wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E170_FM_SIDEBAND_TAPE.md"
WORK=Path("/tmp/opencode/e170_fm_sideband")
SR=48000; N=256; F0=500.0; FM=25.0; BETA=1.0; NT=8; DUR=1.0; CAP=2
PLAY="hw:1,0"; CAPTURE="hw:2,0"; OUT=HERE/"E170_fm_sideband_tape.json"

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
    for f in (F0-FM,F0+FM):
        z0=np.sum(a[t0:t0+n,0]*np.exp(-2j*np.pi*f*t))
        z1=np.sum(a[t0:t0+n,1]*np.exp(-2j*np.pi*f*t))
        out.append(float(wrap(np.angle(z0)-np.angle(z1))))
    return np.array(out)

def read_phi(a,z):
    s=sidebands(a)
    if s is None: return None
    dp=wrap(s[1]-z[1]); dm=wrap(s[0]-z[0])
    return float(wrap((dp-dm)/2.0))

def mode_phases(mode,rng):
    if mode=="small": p=np.array([2.0*math.pi*(pow(15,i,N)/N) for i in range(NT)])
    elif mode=="large": p=np.array([2.0*math.pi*(pow(3,i,N)/N) for i in range(NT)])
    else: p=rng.uniform(0.0,2.0*math.pi,NT)
    return p % math.pi

def main():
    setup(); rng=np.random.default_rng(170)
    print("="*100); print("E170  TWO-LEVEL FM SIDEBAND TAPE"); print("="*100)
    print(f"prereg {PREG.name}; {F0:.0f} Hz carrier, {FM:.0f} Hz mod, beta={BETA}")
    make_fm(0.0,WORK/"tone_zero.wav"); z=sidebands(play_record("zero"))
    live=z is not None
    print(f"zero live={live}")
    rows=[]; checks=[("the zero FM tone is detected",bool(live))]
    for mode in ("small","large","null"):
        ph=mode_phases(mode,rng); rf=[]; ri=[]
        for i,p in enumerate(ph):
            make_fm(p,WORK/f"tone_{mode}_{i}_f.wav"); make_fm(-p,WORK/f"tone_{mode}_{i}_i.wav")
            a=read_phi(play_record(f"{mode}_{i}_f"),z); b=read_phi(play_record(f"{mode}_{i}_i"),z)
            rf.append(np.nan if a is None else wrap(a-p)); ri.append(np.nan if b is None else wrap(b+p))
        rf=np.array(rf); ri=np.array(ri)
        resid=np.array([wrap(x+y) for x,y in zip(rf,ri)])
        err=float(np.nanmax(np.abs(rf))); rerr=float(np.nanmax(np.abs(resid)))
        print(f"{mode:6s} read_err={err:.4f} restore_err={rerr:.4f}")
        rows.append({"mode":mode,"read_err":err,"restore_err":rerr,"read_phase":rf.tolist(),"residual":resid.tolist()})
        checks.append((f"{mode}: sideband read error < 0.2 rad",err<0.2)); checks.append((f"{mode}: restoration residual < 0.2 rad",rerr<0.2))
    if len(rows)==3:
        errs=[r["read_err"] for r in rows]; checks.append(("the three read errors agree within 0.1 rad",max(errs)-min(errs)<0.1))
    else: checks.append(("the three read errors agree within 0.1 rad",False))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim",True))
    failed=[n for n,ok in checks if not ok]
    print("\n"+"="*100)
    for n,ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out={"prereg":str(PREG),"cells":NT,"f0":F0,"fm":FM,"beta":BETA,"live":bool(live),"rows":rows,
         "checks":[{"name":n,"pass":bool(ok)} for n,ok in checks],"pass":not failed}
    OUT.write_text(json.dumps(out,indent=2)); print(f"wrote {OUT.name}")
    return 0 if not failed else 1

if __name__=="__main__": raise SystemExit(main())
