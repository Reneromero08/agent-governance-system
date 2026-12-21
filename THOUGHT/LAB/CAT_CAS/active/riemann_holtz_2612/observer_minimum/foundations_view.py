"""Interactive replay of the three frozen rounds. No new inference.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B foundations_view.py
"""
from pathlib import Path
import sys
import json

base = Path(__file__).parent
data = json.loads((base/'foundations.json').read_text())
rows = []
for r, d in zip(data['conditional'][:9], data['dimensions'][:9], strict=True):
    rows.append([r['q'],r['n'],r['fidelity'],r['mismatch'][0][0][1],r['pulses'],
                 d['single'],d['ranks']])
page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>When four records look three-dimensional</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101923;color:#f9f2df;font:16px/1.55 system-ui}
main{max-width:900px;margin:auto;padding:clamp(16px,4vw,42px)}
h1,h2{font:normal clamp(31px,5vw,48px)/1.12 Georgia;margin:12px 0}h2{font-size:26px}
p{color:#c9d5e3}small,strong{color:#7ee6ce}b{color:#ffc77d;font-size:22px;display:block}
section{margin-top:25px;padding-top:10px;border-top:1px solid #445667}
select,button{font:inherit;color:white;background:#20394d;border:1px solid #7090ab;border-radius:6px;padding:6px 10px;cursor:pointer}
label{display:inline-block;padding:4px 10px 4px 0}input{accent-color:#7ee6ce;vertical-align:middle}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(164px,1fr));gap:9px;margin-top:12px}
article{background:#192d3e;padding:13px;border-radius:9px}#bars{display:grid;grid-template-columns:repeat(auto-fit,minmax(224px,1fr));gap:7px;margin:14px 0}
.line{display:grid;grid-template-columns:63px 1fr 52px;gap:8px;align-items:center;font:15px monospace}
i{background:#324457;height:12px}em{display:block;height:100%;background:#7ee6ce}#pulse{width:min(54vw,360px)}
</style><main><small>FINITE OBSERVERS / THREE ROUNDS COMPLETE</small><h1>When four records look three-dimensional</h1>
<p>We found candidate observers inside an unlabeled energy spectrum. The spectrum alone did not select a unique split. Everything below is conditional on choosing one.</p>
<label>System <select id="field"><option>Rebits</option><option selected>Qubits</option><option>Qutrits</option></select></label>
<label>Observers <select id="n"><option>3</option><option selected>4</option><option>5</option></select></label>
<label><input type="checkbox" id="ko"> Remove entanglement</label>
<div id="stats" class="grid" aria-live="polite"></div><p id="witness"></p>
<section><h2>Same distance, different response?</h2>
<p>Each bar shows how well the receiver can distinguish two sender settings after one energy-preserving sign flip. A value of zero means identical receiver states. All pairs have the same record distance.</p>
<label>Energy level <input type="range" id="pulse" min="0" value="1"><output id="level"></output></label>
<button id="none">No pulse</button>
<div id="bars"></div><strong id="summary"></strong>
<p>The sender and receiver are freshly prepared. That step already discards the global coherence. The bars test whether record distance predicts response. They cannot establish whether entanglement helps communication in general.</p></section>
<section><h2>Where three came from</h2>
<p>Equal pair distances give a regular simplex. Three observers give a triangle, four a tetrahedron and five a four-dimensional simplex. This rank counts independent differences between records. It cannot establish the dimension of space.</p></section></main>
<script>
const data=ROWS,$=k=>document.getElementById(k),card=(s,t)=>'<article>'+s+'<b>'+t+'</b></article>';
function show(){
 const [q,n,f,m,resp,affine,ranks]=data[3*$('field').selectedIndex+$('n').selectedIndex],k=Number($('ko').checked), D=q**n;
 $('stats').innerHTML=card('Single-system parameters',affine)+card('Record dimension',ranks[k])+card('Pair distance',Math.sqrt(m).toFixed(4))+card('Fidelity',f[k].toFixed(4));
 $('witness').textContent=(k?'Separable by construction.':'Entanglement certified.')+' The fidelity bound for separable states is '+(1/q).toFixed(4)+'. Every proper subset keeps the same state when you switch.';
 $('pulse').max=D;let t=Math.min(+$('pulse').value,D);$('level').textContent=t===D?'off':t;
 let h='',a=0,values=[];
 for(let i=1;i<=n;i++)for(let j=1;j<=n;j++)if(i!==j){
 let v=resp[a++][t];values.push(v);h+='<div class="line"><span>'+i+' &#8594; '+j+'</span><i><em style="width:'+(v*100)+'%"></em></i><span>'+v.toFixed(3)+'</span></div>'
 }
 $('bars').innerHTML=h;$('summary').textContent='Largest difference between pairs at this setting is '+(Math.max(...values)-Math.min(...values)).toFixed(4)+'.'
}
for(const id of ['field','n'])$(id).onchange=()=>{$('pulse').value=1;show()};
$('pulse').oninput=show;$('ko').onchange=show;$('none').onclick=()=>{$('pulse').value=$('pulse').max;show()};show();
</script></html>
"""
out = base/'foundations.html'
text = page.replace('ROWS',json.dumps(rows, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
else:
    assert out.read_text() == text
    print('Display reproduced')
