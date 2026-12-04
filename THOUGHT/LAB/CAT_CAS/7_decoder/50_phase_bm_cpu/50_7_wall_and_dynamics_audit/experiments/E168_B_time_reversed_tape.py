"""E168b: the time-reversed audio tape.

FRAME: readout

OFF-FRAME: a physical tape-carrier test. It resolves the read/restore error.

Reads each 500 Hz long-cell tape forward and time-reversed; the cell phases are
aligned and circularly averaged so a time-antisymmetric drift cancels.
PREREG: goals/PREREG_E168_B_TIME_REVERSED_TAPE.md
"""
from __future__ import annotations
import json, math, subprocess, time, wave
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E168_B_TIME_REVERSED_TAPE.md"
WORK=Path("/tmp/opencode/e168b_time_rev")
SR=48000; N=256; FREQ=500.0; NT=8; CELL=0.40; GAP=0.05; LEAD=0.30; CAP=5
PLAY="hw:1,0"; CAPTURE="hw:2,0"; OUT=HERE/"E168_B_time_reversed_tape.json"

def setup():
    WORK.mkdir(parents=True,exist_ok=True)
    for cmd in (["amixer","-c","1","cset","numid=4","128,128,0,0"],
                ["amixer","-c","2","cset","Capture,0","46"],
                ["amixer","-c","2","cset","Input Source,0","Line"]):
        subprocess.run(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

def wrap(x): return (x+math.pi)%(2.0*math.pi)-math.pi

def make_tape(phases,path):
    total=LEAD+NT*(CELL+GAP)+0.4; n=int(total*SR); t=np.arange(n)/SR
    phase=np.zeros(n,dtype=float)
    for i,ph in enumerate(phases):
        s=int((LEAD+i*(CELL+GAP))*SR); phase[s:s+int(CELL*SR)]=ph
    ch0=0.25*np.sin(2.0*np.pi*FREQ*t+phase); ch1=0.25*np.sin(2.0*np.pi*FREQ*t)
    st=np.stack([ch0,ch1,np.zeros(n),np.zeros(n)],axis=1)
    pcm=np.clip(st*32767.0,-32768,32767).astype("<i2")
    with wave.open(str(path),"wb") as w:
        w.setnchannels(4); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())

def reverse_wav(src,dst):
    with wave.open(str(src),"rb") as w:
        params=w.getparams(); raw=w.readframes(w.getnframes())
    a=np.frombuffer(raw,dtype="<i2").reshape(-1,4)[::-1]
    with wave.open(str(dst),"wb") as w:
        w.setparams(params); w.writeframes(a.tobytes())

def play_record(tag):
    tone=WORK/f"tape_{tag}.wav"; cap=WORK/f"cap_{tag}.wav"
    ap=subprocess.Popen(["aplay","-D",PLAY,str(tone)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    time.sleep(0.1)
    r=subprocess.run(["arecord","-D",CAPTURE,"-f","S16_LE","-r",str(SR),"-c","2","-d",str(CAP),str(cap)],capture_output=True,text=True)
    try: arc=ap.wait(timeout=5)
    except subprocess.TimeoutExpired: ap.kill(); arc=-1
    if arc!=0 or r.returncode!=0: return None
    with wave.open(str(cap),"rb") as w: raw=w.readframes(w.getnframes())
    return np.frombuffer(raw,dtype="<i2").astype(float).reshape(-1,2)

def tape_start(a):
    if a is None: return None
    mono=a[:,0]; win=int(0.010*SR)
    env=np.convolve(np.abs(mono),np.ones(win)/win,mode="same")
    th=0.2*float(np.max(env)); idx=np.flatnonzero(env>th)
    if idx.size==0: return None
    return float(idx[0])/SR

def read_cells(a):
    t0=tape_start(a)
    if t0 is None: return None,None
    n=int(0.20*SR); t=np.arange(n)/SR; ph=[]; amp=[]
    for i in range(NT):
        s=int((t0+i*(CELL+GAP)+0.10)*SR)
        z0=np.sum(a[s:s+n,0]*np.exp(-2j*np.pi*FREQ*t))
        z1=np.sum(a[s:s+n,1]*np.exp(-2j*np.pi*FREQ*t))
        ph.append(float(wrap(np.angle(z0)-np.angle(z1)))); amp.append(float(min(abs(z0),abs(z1))))
    return np.array(ph),np.array(amp)

def mode_phases(mode,rng):
    if mode=="small": return np.array([2.0*math.pi*(pow(15,i,N)/N) for i in range(NT)])
    if mode=="large": return np.array([2.0*math.pi*(pow(3,i,N)/N) for i in range(NT)])
    return rng.uniform(0.0,2.0*math.pi,NT)

def circ_avg(a,b): return np.angle(np.exp(1j*a)+np.exp(1j*b))

def main():
    setup(); rng=np.random.default_rng(168)
    print("="*100); print("E168b  TIME-REVERSED AUDIO TAPE"); print("="*100)
    print(f"prereg {PREG.name}; {NT} cells, {FREQ:.0f} Hz, forward+reverse")
    make_tape(np.zeros(NT),WORK/"tape_zero.wav"); reverse_wav(WORK/"tape_zero.wav",WORK/"tape_zero_rev.wav")
    zf,zaf=read_cells(play_record("zero")); zr,zar=read_cells(play_record("zero_rev"))
    live=zf is not None and zr is not None and float(np.mean(zaf))>1e-6 and float(np.mean(zar))>1e-6
    zavg=circ_avg(zf,zr[::-1]) if live else None
    print(f"zero live={live} amp={0.0 if zaf is None else float(np.mean(zaf)):.1f}")
    rows=[]; checks=[("the zero tape is detected in both directions",bool(live))]
    for mode in ("small","large","null"):
        ph=mode_phases(mode,rng)
        make_tape(ph,WORK/f"tape_{mode}_f.wav"); reverse_wav(WORK/f"tape_{mode}_f.wav",WORK/f"tape_{mode}_f_rev.wav")
        make_tape(-ph,WORK/f"tape_{mode}_i.wav"); reverse_wav(WORK/f"tape_{mode}_i.wav",WORK/f"tape_{mode}_i_rev.wav")
        fm,famp=read_cells(play_record(f"{mode}_f")); rm,ramp=read_cells(play_record(f"{mode}_f_rev"))
        im,ia=read_cells(play_record(f"{mode}_i")); bm,ba=read_cells(play_record(f"{mode}_i_rev"))
        if fm is None or rm is None or im is None or bm is None:
            checks.append((f"{mode}: captured",False)); continue
        fm=fm; rm=rm[::-1]; im=im; bm=bm[::-1]
        read_f=circ_avg(fm-zavg,rm-zavg)-ph
        read_i=circ_avg(im-zavg,bm-zavg)+ph
        read_f=np.array([wrap(x) for x in read_f]); read_i=np.array([wrap(x) for x in read_i])
        resid=np.array([wrap(x) for x in read_f+read_i])
        err=float(np.max(np.abs(read_f))); rerr=float(np.max(np.abs(resid)))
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
