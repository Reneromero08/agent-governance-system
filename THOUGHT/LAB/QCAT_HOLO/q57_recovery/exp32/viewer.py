"""Offline instrument for exploring the archived channels. No trial or timing code runs."""
import json

import numpy as np

from .gate_view import check_view
from .simulator import secrets, unpack
from .trial import DRAW, LOG, PANELS, digest, logs, read, require

BASIS = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], np.diag([1, -1])])


def coords(rho):
    return np.einsum("aij,ji->a", BASIS, rho).real


def affine(units, f):
    # units[i,j] is the decoded matrix associated with |i><j|.
    outputs = np.einsum("kij,ijab->kab", BASIS/2, units)
    mat = np.stack([coords(x) for x in outputs], axis=1)
    require(np.linalg.norm(mat[0]-np.eye(4)[0]) < 1e-10, "trace lost")
    require(abs(mat.trace()/4-f) < 1e-10, "wrong Bell value")
    return dict(m=mat[1:].round(13).tolist(), f=round(f, 13))


def archive():
    check_view()
    data, _ = logs()
    seed = read(DRAW)["seed"]
    rec = {}
    for key, row in data[0, "diary"][0]["rows"].items():
        rec[key] = affine(np.array(row["units"])/row["divisor"], row["bell"])
    for n in PANELS:
        for i in range(8):
            for tag, row in (("right", data[n, "qr"][i]), ("wrong", data[n, "control"][i]["wrong"])):
                units = 2*unpack(row["choi"]).reshape(2, 2, 2, 2).swapaxes(1, 2)
                item = affine(units, row["bell"])
                for x, result in zip(secrets(seed, n, i), row["message_outputs"], strict=True):
                    pred = item["m"] @ coords(x @ x.conj().T)
                    require(np.linalg.norm(pred-coords(unpack(result))[1:]) < 1e-10,
                            "interactive projection changed an archived message")
                rec[f"{tag}-{n}-{i}"] = item
    return json.dumps(rec, separators=(",", ":"), sort_keys=True, allow_nan=False)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>The diary after loss · QCH 32</title>
<style>
*{box-sizing:border-box}body{background:#101820;color:#edf4f8;margin:0;font:16px/1.5 system-ui,sans-serif}
main{max-width:980px;padding:clamp(16px,4vw,44px);margin:auto}header{border-top:3px solid #99e8df;padding-top:16px}
small,output,.num{font:14px/1.5 ui-monospace,monospace;font-variant-numeric:tabular-nums}
small{color:#99e8df;letter-spacing:.11em}h1{font:clamp(36px,6vw,62px)/1.08 Georgia,serif;margin:.3em 0}
p{color:#bed0dc;margin:.6em 0 1.2em;max-width:72ch}h2{font-size:18px;margin:0 0 .6em}
section{border-top:1px solid #415565;padding:19px 0}label{display:block;color:#cfdce6}
.row,.metrics{display:flex;flex-wrap:wrap;gap:14px;align-items:center}.row label{flex:1 1 220px}
input,select,button{font:inherit;cursor:pointer;color:inherit;accent-color:#99e8df}
input,select{width:100%;margin:6px 0}select,button{background:#1d2d3b;border:1px solid #506879;border-radius:6px;padding:8px}
button{min-width:62px}button:hover{border-color:#99e8df}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #ffcd7e}
[hidden]{display:none!important}output{float:right;color:#ffcd7e}.metrics{gap:1px;background:#425661}
.metric{flex:1 1 200px;background:#172530;padding:16px}.metric strong{display:block;font:32px/1.35 ui-monospace,monospace}
#axes{display:grid;grid-template-columns:24px 1fr;gap:16px;align-items:center}
.pair{display:grid;grid-template-columns:1fr 74px;align-items:center;gap:6px 10px}
.track{position:relative;height:12px;background:#263844;border-radius:2px}
.track:after{content:"";position:absolute;left:50%;width:1px;top:-3px;bottom:-3px;background:#e4eff7}
.bar{position:absolute;height:100%}.a{background:#ffcd7e}.b{background:#91eadf}
.num{text-align:right}.legend{font-weight:600}.keyA{color:#ffcd7e}.keyB{color:#91eadf}
footer{overflow-wrap:anywhere;font-size:13px;color:#aebfcb}footer a{color:#99e8df}
#note{min-height:3em;margin-bottom:0}
</style></head>
<body><main>
<header><small>QCH &nbsp; / &nbsp; EXPERIMENT 32</small><h1>The diary after loss</h1>
<p>Can Bob still read a qubit after the interior disappears? Try <b>|+i⟩</b> and <b>|−i⟩</b>. The original receiver gives the same answer for both. Switch to the repair and watch Y change sign.</p></header>
<section><div class="row">
<label>Receiver<select id="mode">
<option value="original">Original · best X recovery</option><option value="missing_coupling">Local H only · no coupling</option>
<option value="repair">Repaired · one new coupling</option><option value="direct">Direct transfer</option>
<option value="right">Emission code · correct gates</option><option value="wrong">Emission code · mismatched gates</option></select></label>
<label id="length" hidden>Emissions<select id="count"><option>4</option><option>8</option><option>64</option><option>512</option></select></label>
<label id="sample" hidden>Case<select id="index"><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option><option>5</option><option>6</option><option>7</option></select></label>
</div><p id="note"></p></section>
<section><h2>Prepare the diary</h2>
<div class="row"><label>Polar angle θ <output id="to"></output><input id="theta" type="range" min="0" max="180" value="90"></label>
<label>Relative phase φ <output id="po"></output><input id="phi" type="range" min="0" max="360" value="90"></label></div>
<div class="row" id="presets"><button data-pos="0,0">|0⟩</button><button data-pos="180,0">|1⟩</button>
<button data-pos="90,0">|+⟩</button><button data-pos="90,180">|−⟩</button>
<button data-pos="90,90">|+i⟩</button><button data-pos="90,270">|−i⟩</button></div></section>
<section><h2>Which distinctions survive?</h2>
<p class="legend"><span class="keyA">Diary</span> &nbsp; / &nbsp; <span class="keyB">Bob’s output</span> &nbsp; · &nbsp; −1 to +1</p>
<div id="axes"></div></section>
<section><div class="metrics" aria-live="polite">
<div class="metric">This message<strong id="message"></strong></div>
<div class="metric">Bell fidelity<strong id="bell"></strong></div>
<div class="metric">Output purity<strong id="purity"></strong></div></div>
<p>A single message can survive even when other messages disappear. Bell fidelity asks whether the channel preserves an unknown qubit’s connection to an untouched reference. Purity falls to 50% for a fully mixed output.</p>
</section>
<footer>Offline reconstruction from the saved channel matrices. No new trial. The two longest streams use a disjoint-wire simulation. Displayed percentages are rounded.
<br><a href="DIARY.md">Exact circuit</a> · <a href="CASES.md">All costs and cases</a> · <a href="README.md">Report</a>
<br>Ledger SHA-256 &nbsp; __HASH__</footer>
</main>
<script>
"use strict";
const cases=__DATA__;
const byId=id=>document.getElementById(id);
const copy={
  original:"Only X reaches Bob. The Y and Z components disappear. Even a perfect decoder is limited to 50% Bell fidelity.",
  missing_coupling:"A local operation on the lost side leaves Bob’s state unchanged. The phase alone cannot rescue the diary.",
  repair:"One new interaction before loss moves the missing information into reach. Bob uses his half of the shared pair to correct the radiation.",
  direct:"The sender skips scrambling and moves the diary to the outgoing wire. This uses fewer gates than preserving the original scramble.",
  right:"Bob uses the public gate values to fold the radiation into three retained qubits. He keeps one qubit at the end.",
  wrong:"The wiring is identical, but the gate values belong to a different code. Failed recovery attempts contribute a mixed answer."
};
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const pct=x=>(100*Math.max(0,Math.min(1,x))).toFixed(3)+"%";
function calculate(item,t,p){
  const x=[Math.sin(t)*Math.cos(p),Math.sin(t)*Math.sin(p),Math.cos(t)];
  const y=item.m.map(row=>dot(row,[1,...x]));
  return {x,y,message:(1+dot(x,y))/2,purity:(1+dot(y,y))/2};
}
function draw(){
  const mode=byId("mode").value, code=mode==="right"||mode==="wrong";
  byId("length").hidden=byId("sample").hidden=!code;
  const item=cases[code?mode+"-"+byId("count").value+"-"+byId("index").value:mode];
  const t=+byId("theta").value,p=+byId("phi").value;
  byId("note").textContent=copy[mode];
  byId("to").textContent=t+"°";byId("po").textContent=p+"°";
  const r=calculate(item,t*Math.PI/180,p*Math.PI/180);
  byId("axes").innerHTML=["X","Y","Z"].map((label,i)=>{
    let parts=[r.x[i],r.y[i]].map((v,k)=>{
      if(Math.abs(v)<.00005)v=0;
      const width=Math.abs(v)*50, left=50+Math.min(0,v)*50;
      return '<div class="track"><div class="bar '+(k?"b":"a")+'" style="left:'+left+'%;width:'+width+'%"></div></div><span class="num '+(k?"keyB":"keyA")+'">'+(v>0?"+":"")+v.toFixed(4)+'</span>';
    });
    return "<b>"+label+"</b><div class='pair'>"+parts.join("")+"</div>";
  }).join("");
  byId("message").textContent=pct(r.message);
  byId("purity").textContent=pct(r.purity);
  byId("bell").textContent=pct(item.f);
}
for(const id of ["mode","count","index","theta","phi"])byId(id).addEventListener("input",draw);
for(const b of document.querySelectorAll("button[data-pos]"))b.onclick=()=>{
  [byId("theta").value,byId("phi").value]=b.dataset.pos.split(",");draw();
};
draw();
</script></body></html>"""

if __name__ == "__main__":
    print(PAGE.replace("__DATA__", archive()).replace("__HASH__", digest(LOG.read_bytes())))
