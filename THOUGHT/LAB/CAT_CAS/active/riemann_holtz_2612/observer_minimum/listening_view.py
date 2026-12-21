"""Show what one receiver can decode from the registered runs.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B listening_view.py
"""
import json
from pathlib import Path
import sys

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Who can I hear?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1722;color:#eaf3fc;font:16px/1.5 system-ui}
main{max-width:900px;margin:auto;padding:clamp(14px,4vw,36px)}small{font:600 12px monospace;letter-spacing:.12em;color:#85e9d9}
h1{font:normal clamp(32px,5vw,48px) Georgia;margin:.3em 0}h2{font-size:20px;margin:0}
p{color:#c4d4e0;margin:.65em 0}article{background:#13293b;padding:clamp(12px,3vw,24px);border-radius:14px;margin:1em 0}
svg{width:100%;display:block;margin:auto}strong,a{color:#89e7db}b{color:#ffd28c}
label,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}input{flex:auto;min-width:110px;accent-color:#89e7db}
select{color:#eaf4ff;background:#24435b;font:inherit;padding:6px 10px;max-width:100%;border:1px solid #52728a;border-radius:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px;margin:1em 0}
.grid div{border-top:1px solid #497087;padding-top:8px}output{font-weight:600}em{display:block;font:normal 28px Georgia;margin:5px 0}
</style>
<main><small>QUANTUM GEOMETRY &nbsp; / &nbsp; 09</small>
<h1>Who can I hear?</h1>
<p>Stay at one station. A distant sender launches the same bit repeatedly. A click reveals the bit. Silence leaves you guessing. Which senders can you hear with at least 95% accuracy?</p>
<article>
<nav><label>Network<select id="case"></select></label><label>Launches<select id="copies"><option>1</option><option>16</option><option selected>256</option><option>4096</option></select></label></nav>
<p><b>Can reach you</b> &nbsp; <strong>Reliable with continuous listening</strong></p>
<svg id="plot" viewBox="0 0 720 315" role="img" aria-label="Reachable and reliable senders over time"></svg>
<label>Deadline<input aria-label="Deadline" id="t" type="range" min="0" max="5" value="5"><output id="stamp"></output></label>
<p id="window" aria-live="polite"></p>
<p>Each horizontal interval doubles the deadline. The vertical scale uses log(1 + count). Points are medians over the tested observers. The cubic layout is a supplied control.</p>
</article>
<article>
<h2>Change how you listen</h2>
<div class="grid"><div>Last step only<em id="last"></em></div><div>Best snapshot<em id="best"></em></div><div>Listen throughout<em id="listen"></em></div><div>Fixed launch port<em id="port_zero"></em></div></div>
<p>Reliable sender counts. Best snapshot gets to choose the time separately for each sender. Fixed port uses continuous listening. All other methods randomize the launch port.</p>
<p id="info"></p>
</article>
<article>
<h2>Send one probe from your own station</h2>
<p id="local"></p>
<p>This prediction uses only first returns. It sums the information from alternative one-bit experiments with one launch each. It cannot identify the senders or predict the entire distribution.</p>
</article>
<a href="LISTENING.md">Proof and costs</a> &middot; <a href="listening.json">Ledger</a> &middot; <a href="conservation.html">Previous experiment</a>
</main>
<script>
const data=DATASET,get=id=>document.getElementById(id),num=x=>x.toLocaleString('en-US',{maximumFractionDigits:3});
const names={squares:'Forced squares',anonymous:'Anonymous',cubic:'Cubic control'};
get('case').innerHTML=data.map((d,i)=>'<option value="'+i+'">'+names[d.arm]+' / '+d.ports+' ports / '+num(d.n)+'</option>').join('');
get('case').value=data.findIndex(d=>d.n===196608&&d.ports===3);
function tag(x,y,t,align='middle'){return '<text x="'+x+'" y="'+y+'" fill="#bfd4e4" font-size="16" text-anchor="'+align+'">'+t+'</text>'}
function draw(){
 const d=data[+get('case').value],m=d.median,i=+get('t').value,r=get('copies').selectedIndex,a=m[i],s=a.measurements;
 const X=j=>97+116*j,Y=v=>260-229*Math.log1p(v)/Math.log(d.n);
 let svg='';
 for(const v of [0,10,100,1000,10000,d.n-1]){
  const y=Y(v);
  svg+='<path d="M90 '+y+' H690" stroke="#37566f"/>'+tag(80,y+5,num(v),'end');
 }
 for(let j=0;j<6;j++)svg+=tag(X(j),284,m[j].t);
 svg+=tag(390,310,'Steps per launch')+'<path d="M'+X(i)+' 15V265" stroke="#fff" stroke-dasharray="4 5"/>';
 for(const [vals,c] of [[m.map(v=>v.reachable),'#ffd28c'],[m.map(v=>v.measurements.listen[r][0]),'#89e7db']]){
  svg+='<polyline points="'+vals.map((v,j)=>X(j)+','+Y(v)).join(' ')+'" stroke="'+c+'" fill="none" stroke-width="3"/>';
  vals.forEach((v,j)=>svg+='<circle cx="'+X(j)+'" cy="'+Y(v)+'" r="'+(j===i?7:4)+'" fill="'+c+'"/>');
 }
 get('plot').innerHTML=svg;get('stamp').textContent=a.t+(a.t===1?' step':' steps');
 for(const key of ['last','best','listen','port_zero'])get(key).textContent=num(s[key][r][0]);
 const slope=i?d.slopes.listen[r][i-1][0]:null;
 get('window').innerHTML='<b>'+num(a.reachable)+' reachable</b> &middot; <strong>'+num(s.listen[r][0])+' reliable</strong>. '+(slope===null?'No doubling exponent for this window.':'The reliable count grew with exponent '+slope.toFixed(2)+'. Cubic growth would give 3.');
 get('info').textContent='Including weak signals, the sum is '+num(s.listen[r][1])+' bits across '+num(d.n-1)+' separate sender experiments. Each message costs up to '+num(a.t*d.ports*[1,16,256,4096][r])+' serial contact slots.';
 get('local').textContent='Through step '+a.t+', the sum of the probabilities that a probe has not yet returned is '+num(s.listen[0][1])+'. This predicts the same number of aggregate bits available from the other stations in one-launch tests.';
}
get('case').onchange=get('copies').onchange=get('t').oninput=draw;draw();
</script></html>
"""
out = Path(__file__).with_name('listening.html')
panels = json.loads(out.with_suffix('.json').read_text())['panels']
data = [{k: v for k, v in entry.items() if k != 'samples'} for entry in panels]
text = PAGE.replace('DATASET', json.dumps(data, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
elif out.read_text() != text:
    raise SystemExit('Display differs from the ledger')
else:
    print('Display matches ledger')
