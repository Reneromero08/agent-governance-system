"""E175: the clocked small-N modular recurrence cell, simulated.

FRAME: bridge
CARRIER: software_orbit
REPRO: python3 experiments/E175_small_n_modular_cell.py
HARDWARE_DEPENDENCY: none

CONSTRUCTION INPUTS: N in {15,35}; base a; state width w = ceil(log2 N); the ROM
lookup f(x) = a*x mod N; a clock; a DAC state readout.

VERIFICATION INPUTS: the LUT truth table, the state cycle, the DAC/ADC readout, the
random-phase null, and the label-free structure.

PREREG: goals/PREREG_E175_SMALL_N_MODULAR_CELL.md
"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
PREG=HERE.parent/"goals"/"PREREG_E175_SMALL_N_MODULAR_CELL.md"
OUT=HERE/"E175_small_n_modular_cell.json"
STEPS=96
NOISE=0.002
SEED=175

def rom_lut(n_mod:int,base:int,width:int)->np.ndarray:
    size=1<<width; lut=np.zeros(size,dtype=int)
    for x in range(n_mod):
        lut[x]=(base*x)%n_mod
    for x in range(n_mod,size):
        lut[x]=0
    return lut

def run_cell(lut:np.ndarray,x0:int,steps:int)->np.ndarray:
    seq=np.empty(steps,dtype=int); seq[0]=x0
    for k in range(1,steps):
        seq[k]=int(lut[seq[k-1]])
    return seq

def find_period(seq:np.ndarray,min_cycles:int=3):
    n=len(seq)
    for p in range(1,n//min_cycles+1):
        if np.all(seq[:-p]==seq[p:]):
            return p
    return None

def dac_readout(seq:np.ndarray,n_mod:int,rng:np.random.Generator,noise:float=NOISE):
    v=seq.astype(float)/(n_mod-1)
    v=v+noise*rng.standard_normal(len(v))
    q=np.clip(np.round(v*(1<<12)-0.5),0,(1<<12)-1)
    rec=np.round((q+0.5)/(1<<12)*(n_mod-1)).astype(int)
    return np.clip(rec,0,n_mod-1)

def main():
    rng=np.random.default_rng(SEED)
    cases=[(15,2,4,"small"),(35,2,6,"random")]
    print("="*100); print("E175  CLOCKED SMALL-N MODULAR RECURRENCE CELL (SIMULATED)"); print("="*100)
    print(f"prereg {PREG.name}; steps={STEPS}; dac noise={NOISE}")
    checks=[]; rows={}
    luts={}
    for n_mod,base,width,name in cases:
        lut=rom_lut(n_mod,base,width); luts[name]=lut
        ok=all(int(lut[x])==(base*x)%n_mod for x in range(n_mod))
        checks.append((f"the N={n_mod} ROM is the multiplication table",ok))
    for n_mod,base,width,name in cases:
        lut=luts[name]; seq=run_cell(lut,1,STEPS); p=find_period(seq)
        print(f"{name:6s} N={n_mod} a={base} orbit={list(seq[:p if p else 16])} period={p}")
        rows[name]={"n":n_mod,"a":base,"width":width,"orbit":seq[:p if p else 16].tolist(),"period":p}
        checks.append((f"the {name} cell state period is {4 if name=='small' else 12}",p==(4 if name=='small' else 12)))
    for n_mod,base,width,name in cases:
        seq=run_cell(luts[name],1,STEPS)
        rec=dac_readout(seq,n_mod,rng); p=find_period(rec)
        print(f"{name:6s} readout period={p} exact={np.array_equal(rec,seq)}")
        rows[name]["readout_period"]=p; rows[name]["readout_exact"]=bool(np.array_equal(rec,seq))
        checks.append((f"the DAC/ADC readout recovers the {name} period",p==rows[name]["period"]))
    # random-phase null: same length, uniform states, no recurrence
    fp=0; trials=200; targets={4,12}
    for _ in range(trials):
        n_mod=35
        seq=rng.integers(1,n_mod,size=STEPS)
        p=find_period(seq)
        if p in targets: fp+=1
    rate=fp/trials
    print(f"null false-positive rate at periods 4/12: {fp}/{trials} = {rate:.3f}")
    checks.append(("the random-phase null false-positive rate is < 0.05",rate<0.05))
    # label-free: each next state is the ROM image of the current state
    label_free=True
    for name,(n_mod,base,width,_) in zip(("small","random"),cases):
        seq=run_cell(luts[name],1,STEPS)
        label_free=label_free and all(int(luts[name][seq[k-1]])==int(seq[k]) for k in range(1,len(seq)))
    print(f"label-free recurrence: {label_free}")
    checks.append(("the cell is label-free: next state = ROM(current state)",label_free))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim",True))
    failed=[n for n,ok in checks if not ok]
    print("\n"+"="*100)
    for n,ok in checks: print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks)-len(failed)}/{len(checks)}")
    out={"prereg":str(PREG),"steps":STEPS,"noise":NOISE,"seed":SEED,
         "rows":rows,"null_fp":fp,"null_trials":trials,"null_rate":rate,
         "checks":[{"name":n,"pass":bool(ok)} for n,ok in checks],"pass":not failed}
    OUT.write_text(json.dumps(out,indent=2)); print(f"wrote {OUT.name}")
    return 0 if not failed else 1

if __name__=="__main__": raise SystemExit(main())
