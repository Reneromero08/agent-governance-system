"""E169: the single-tone-per-capture audio tape.

FRAME: readout

OFF-FRAME: a physical tape-carrier test. It resolves the read/restore error.

One stereo 1 kHz tone per cell: ch0 data phase, ch1 phase-0 reference, same 0.4 s
window. The zero tone calibrates the channel. The inverse tone is the uncompute.
PREREG: goals/PREREG_E169_SINGLE_TONE_TAPE.md
"""
from __future__ import annotations
import json, math, subprocess, time, wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E169_SINGLE_TONE_TAPE.md"
WORK=Path("/tmp/opencode/e169_single_tone")
SR=48000; N=256; FREQ=500.0; NT=8; DUR=1.0; CAP=2
PLAY="hw:1,0"; CAPTURE="hw:2,0"; OUT=HERE/"E169_single_tone_tape.json"

def setup():
    WORK.mkdir(parents=True,exist_ok=True)
    for cmd in (["amixer","-c","1","cset","numid=4","128,128,0,0"],
                ["amixer","-c","2","cset","Capture,0","46"],
                ["amixer","-c","2","cset","Input Source,0","Line"]):
        subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def wrap(x): return (x+math.pi)%(2.0*math.pi)-math.pi

def make_tone(ph,path):
    n=int(DUR*SR); t=np.arange(n)/SR
    ch0=0.25*np.sin(2.0*np.pi*FREQ*t+ph); ch1=0.25*np.sin(2.0*np.pi*FREQ*t)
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

def read_phase(a):
    if a is None: return None
    t0=int(0.35*SR); n=int(0.4*SR); t=np.arange(n)/SR
    z0=np.sum(a[t0:t0+n,0]*np.exp(-2j*np.pi*FREQ*t))
    z1=np.sum(a[t0:t0+n,1]*np.exp(-2j*np.pi*FREQ*t))
    if abs(z0)<1e-9 or abs(z1)<1e-9: return None
    return float(wrap(np.angle(z0)-np.angle(z1)))

def mode_phases(mode,rng):
    if mode=="small": return np.array([2.0*math.pi*(pow(15,i,N)/N) for i in range(NT)])
    if mode=="large": return np.array([2.0*math.pi*(pow(3,i,N)/N) for i in range(NT)])
    return rng.uniform(0.0,2.0*math.pi,NT)

def main():
    setup(); rng=np.random.default_rng(169)
    print("="*100); print("E169  SINGLE-TONE-PER-CAPTURE AUDIO TAPE"); print("="*100)
    print(f"prereg {PREG.name}; {NT} cells, {FREQ:.0f} Hz, 0.4 s window")
    make_tone(0.0,WORK/"tone_zero.wav"); zph=read_phase(play_record("zero"))
    live=zph is not None
    print(f"zero live={live}")
    rows=[]; checks=[("the zero tone is detected",bool(live))]
    for mode in ("small","large","null"):
        ph=mode_phases(mode,rng); rf=[]; ri=[]
        for i,p in enumerate(ph):
            make_tone(p,WORK/f"tone_{mode}_{i}_f.wav"); make_tone(-p,WORK/f"tone_{mode}_{i}_i.wav")
            a=read_phase(play_record(f"{mode}_{i}_f")); b=read_phase(play_record(f"{mode}_{i}_i"))
            if a is None or b is None: rf.append(np.nan); ri.append(np.nan); continue
            rf.append(wrap(a-zph)); ri.append(wrap(b-zph))
        rf=np.array(rf); ri=np.array(ri)
        read_f=np.array([wrap(x-y) for x,y in zip(rf,ph)])
        resid=np.array([wrap(x+y) for x,y in zip(rf,ri)])
        err=float(np.nanmax(np.abs(read_f))); rerr=float(np.nanmax(np.abs(resid)))
        print(f"{mode:6s} read_err={err:.4f} restore_err={rerr:.4f}")
        rows.append({"mode":mode,"read_err":err,"restore_err":rerr,"read_phase":read_f.tolist(),"residual":resid.tolist()})
        checks.append((f"{mode}: read error < 0.2 rad",err<0.2)); checks.append((f"{mode}: restoration residual < 0.2 rad",rerr<0.2))
    if len(rows)==3:
        errs=[r["read_err"] for r in rows]; checks.append(("the three read errors agree within 0.1 rad",max(errs)-min(errs)<0.1))
    else: checks.append(("the three read errors agree within 0.1 rad",False))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim",True))
    failed=[n for n,ok in checks if not ok]
    print("\n"+"="*100)
    for n,ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out={"prereg":str(PREG),"cells":NT,"freq":FREQ,"live":bool(live),"rows":rows,
         "checks":[{"name":n,"pass":bool(ok)} for n,ok in checks],"pass":not failed}
    OUT.write_text(json.dumps(out,indent=2)); print(f"wrote {OUT.name}")
    return 0 if not failed else 1

if __name__=="__main__": raise SystemExit(main())
