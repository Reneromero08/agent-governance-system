"""Compare occupation of the protected space to quantum recovery.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B common_law_view.py
"""
import json
from pathlib import Path
from fractions import Fraction
from common_law_check import verify_walk

base = Path(__file__).parent
ledger = json.loads((base/'common_law.json').read_text())
f, t, moves = verify_walk(False)
for case in ledger['cases']:
    for out in case.get('loss', []):
        assert out['unflagged_entanglement_fidelity'] == f
        assert out['retained_contrast'] == t
hit = float(Fraction(f))
model = dict(limit=[hit, 1-hit, 0, 0], moves=moves)
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Does returning restore the record?</title>
<style>
*{box-sizing:border-box}body{background:#0d1926;color:#f2f6f8;font:17px/1.55 system-ui;margin:0}
main{max-width:890px;margin:auto;padding:clamp(15px,4vw,40px)}h1{font:normal clamp(34px,5vw,54px)/1.1 Georgia;margin:14px 0}
h2{font:normal 25px Georgia;margin:0 0 12px}p{color:#c5d4de}a,small{color:#8fe2c9}
section{border-radius:18px;background:#182b3e;padding:22px;margin:20px 0}
button{font:inherit;background:#1a3047;border:1px solid #6c8295;border-radius:12px;color:inherit;padding:9px 14px;cursor:pointer;margin:5px}
button[aria-pressed=true]{background:#8fe2c9;color:#0b2028}
input{width:100%;accent-color:#8fe2c9}b{color:#ffda95}output{font-weight:bold}
.row{display:flex;justify-content:space-between;gap:10px;align-items:center}
.bar{margin:6px 0 22px;border-radius:7px;height:24px;background:#0a1929;overflow:hidden}
.fill{height:100%;background:#8fe2c9}#faith{background:#ffcb7c}
footer{font-size:15px;color:#bed1e1}
</style><main><small>ONE LAW / THREE PARTS / ONE QUTRIT</small>
<h1>Does returning restore the record?</h1>
<p>One of three parts is lost. The other two still contain the whole quantum record. Compare immediate decoding with letting the original law run after a blank, maximally mixed replacement.</p>
<button id="blind">No location supplied</button><button id="flag">Decode the known pair</button>
<section><h2 id="heading"></h2>
<div class="row"><span>Population in the protected space</span><output id="inside"></output></div>
<div class="bar"><div id="pop" class="fill"></div></div>
<div class="row"><span>Entanglement fidelity</span><output id="overlap"></output></div>
<div class="bar"><div id="faith" class="fill"></div></div>
<p id="explain"></p>
<label for="moves">Noise events on active paths &nbsp; <b id="step"></b></label>
<input type="range" min="0" max="60" value="10" id="moves">
<button id="start">Just replaced</button><button id="end">Long-time limit</button>
</section>
<p>To test a full quantum record, start with a reference entangled with it. The gold bar measures the overlap with that original joint state. The green bar counts every return to the protected space, including returns carrying a different logical state.</p>
<footer>All three loss locations give the same result. The slider counts steps in the exact displacement walk with stopped paths held fixed. These are event counts in one representation, not elapsed physical time. The limiting fidelity also follows directly from the generator. The known-pair intervention uses an external decoder and re-encoding for comparison.<br>
<a href="COMMON_LAW_RESULT.md">Read the proof</a> &nbsp; <a href="common_law.json">Ledger</a></footer></main>
<script>
const data=DATA, el=id=>document.getElementById(id);
let known=false,limit=true;
function draw(){
 const n=Number(el('moves').value);
 let p=[1/9,0,8/9,0];
 for(let i=0;i<n;i++)p=p.map((_,k)=>(k<2?p[k]:0)+(data.moves[0][k]*p[2]+data.moves[1][k]*p[3])/24);
 if(limit)p=data.limit;
 if(known)p=[1,0,0,0];
 const pct=x=>(100*x).toFixed(2)+'%';
 el('pop').style.width=el('inside').textContent=pct(p[0]+p[1]);
 el('faith').style.width=el('overlap').textContent=pct(p[0]);
 el('blind').setAttribute('aria-pressed',String(!known));
 el('flag').setAttribute('aria-pressed',String(known));
 el('heading').textContent=known?'Decode and re-encode immediately':'Let the same dynamics continue';
 el('step').textContent=known?'Decoder applied':limit?'Long-time limit':String(n);
 el('explain').textContent=known?'Any surviving pair is enough when its identity is known.':limit?'All paths return. Entanglement fidelity stops at 5/21. Only 1/7 of the original contrast survives.':'Some paths have already stopped. A return can change the logical state.';
 for(const id of ['moves','start','end'])el(id).disabled=known;
}
el('start').onclick=()=>{limit=false;el('moves').value=0;draw()};
el('end').onclick=()=>{limit=true;draw()};
el('moves').oninput=()=>{limit=false;draw()};
el('blind').onclick=()=>{known=false;draw()};
el('flag').onclick=()=>{known=true;draw()};draw();
</script></html>
""".replace('DATA', json.dumps(model))
path = base/'common_law.html'
if path.exists():
    assert path.read_text() == html
else:
    with path.open('x') as f:
        f.write(html)
print('Interactive walk matches ledger and exact checker')
