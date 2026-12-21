"""Interactive information profiles from the frozen ledger.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B disturbance_view.py
"""
from pathlib import Path
import json

base = Path(__file__).parent
data = json.loads((base/'disturbance.json').read_text())['triangle'][1]
payload = dict(repeat=data['repetition'], shared=data['witness']['information'],
               rows=data['witness']['words'])
html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Where does the phase live?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#131c2c;color:#edf5fc;font:17px/1.55 system-ui}
main{max-width:930px;margin:auto;padding:clamp(15px,4vw,44px)}
h1,h2{font:normal clamp(34px,6vw,55px)/1.1 Georgia;margin:12px 0}h2{font-size:27px;color:#94e5cc}
p{color:#c2d1e0;margin:10px 0}a,small{color:#8fe2ca}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(310px,100%),1fr));gap:20px;margin:18px 0}
section{border:1px solid #33465e;background:#1a293d;border-radius:18px;padding:20px}
button{color:inherit;background:#283a54;border:1px solid #6f829d;border-radius:12px;padding:9px 14px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#a5ead4;color:#102137}
svg{width:100%;max-width:360px;margin:auto;display:block}
text{fill:#edf5fc;text-anchor:middle;font:20px system-ui}
text.big{font:bold 26px system-ui}
#status{color:#ffda92;font-size:22px;line-height:1.25}
label{display:block;margin-top:10px}input{accent-color:#9adfc6}
input[type=range]{width:100%}code{white-space:pre-wrap;font-size:15px;color:#ffda92}
</style><main>
<small>LOCALITY / ROUND 3 OF 3</small>
<h1>Where does the phase live?</h1>
<p>Three corners, three levels apiece. Switch between an ordinary repetition code and a quantum code that shares the record. Select the corners you can still access.</p>
<button id="repeat">Repetition</button> <button id="shared">Shared qutrit</button>
<label><input type="checkbox" id="dephase"> Destroy phase coherence in the digit basis</label>
<div class="grid"><section>
<svg viewBox="0 0 320 250" role="img" aria-label="Selected boundary shares" id="triangle"></svg>
<div style="text-align:center"><button id="A">A</button> <button id="B">B</button> <button id="C">C</button></div>
<p>The lines show a selection of shares. No physical links were measured.</p>
</section><section>
<small id="which"></small><h2 id="status"></h2>
<p id="info"></p>
<label for="angle">Input phase <span id="degrees"></span></label>
<input type="range" min="0" max="360" value="45" id="angle">
<svg viewBox="0 0 320 155" role="img" aria-label="Input and recoverable phase" id="phase"></svg>
<p>The dial illustrates an equal superposition of records 0 and 1. A dash means the phase cannot be recovered.</p>
</section></div>
<h2>What the three corners store</h2>
<code id="words"></code>
<p id="read"></p>
<p>The score is mutual information with a maximally entangled reference, in base-three units. It measures correlations across the entire code, independently of the example phase above. A score of two here gives access to the full quantum record. One retains the classical digit. Zero reveals neither.</p>
<a href="DISTURBANCE_RESULT.md">Proof and limits</a> &nbsp; <a href="disturbance.json">Ledger</a>
<script>
const model=DATA,el=x=>document.getElementById(x),names=['A','B','C'],xy=[[160,38],[48,210],[272,210]];
let mask=3,mode='shared';
function render(){
 const on=i=>Boolean(mask&(1<<i)),loss=el('dephase').checked;
 const key=names.filter((_,i)=>on(i)).join('')||'empty',score=model[mode][key][Number(loss)];
 for(const m of ['shared','repeat'])el(m).setAttribute('aria-pressed',String(mode===m));
 el('which').textContent=key==='empty'?'NO CORNERS':key+' AVAILABLE';
 el('status').textContent=['No logical information','Classical digit only','Full quantum state'][score];
 el('info').textContent='Reference information: '+score+' / 2';
 let diagram='';
 for(let i=0;i<3;i++)for(let j=0;j<i;j++)if(on(i)&&on(j))
  diagram+='<path d="M'+xy[i].join(' ')+' L'+xy[j].join(' ')+'" stroke="#99eace" stroke-width="4"/>';
 names.forEach((s,i)=>{
  el(s).setAttribute('aria-pressed',String(on(i)));
  diagram+='<g transform="translate('+xy[i].join(' ')+')"><circle r="31" stroke="'+(on(i)?'#99eace':'#44546b')+'" stroke-width="3" fill="#1b3345"/><text y="8" class="big">'+s+'</text></g>';
 });
 el('triangle').innerHTML=diagram;
 const a=Number(el('angle').value)*Math.PI/180;
 el('degrees').textContent=el('angle').value+' degrees';
 el('phase').innerHTML=['Input','Recovered'].map((s,i)=>'<g transform="translate('+(80+160*i)+' 60)"><circle r="48" fill="none" stroke="#69829a" stroke-width="2"/>'+
 (i===0||score===2?'<path d="M0 0 L'+(42*Math.cos(a))+' '+(-42*Math.sin(a))+'" stroke="#ffda92" stroke-width="5" stroke-linecap="round"/>':'<text y="6">&#8212;</text>')+
 '<text y="82">'+s+'</text></g>').join('');
 el('words').textContent=model.rows.map((xs,i)=>i+'  ->  '+(mode==='repeat'?String(i).repeat(3):xs.map(x=>x.join('')).join(loss?' or ':' + '))).join('\\n');
 el('read').textContent=mode==='repeat'?'Each single corner can already read the digit.':loss?'Each row is now a random mixture. Any pair still identifies its row.':'Each row is a coherent sum with equal amplitudes. Any pair can decode the state if we know which corner was lost.';
}
names.forEach((s,i)=>el(s).onclick=()=>{mask^=1<<i;render()});
for(const s of ['repeat','shared'])el(s).onclick=()=>{mode=s;render()};
el('angle').oninput=el('dephase').onchange=render;render();
</script></main></html>
""".replace('DATA', json.dumps(payload, separators=(',', ':')))
path = base/'disturbance.html'
if path.exists():
    assert path.read_text() == html
else:
    with path.open('x') as f:
        f.write(html)
print('Interactive profiles match ledger')
