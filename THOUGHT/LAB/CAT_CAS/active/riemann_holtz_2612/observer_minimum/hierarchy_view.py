"""Replay the matched inputs from the frozen ledger, without interpolation claims.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B hierarchy_view.py
"""
import json
from pathlib import Path
import sys

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>What can seven modes miss?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0a1621;color:#e8f3f8;font:16px/1.5 system-ui}
main{max-width:920px;margin:auto;padding:clamp(16px,4vw,40px)}h1{font:normal clamp(30px,5vw,48px) Georgia;margin:12px 0}
small{font:600 12px monospace;letter-spacing:.12em;color:#85e9d9}
p{color:#c0d0de;margin:.65em 0}article{padding:clamp(12px,3vw,24px);background:#13293b;border-radius:14px;margin:15px 0}
label{display:flex;align-items:center;gap:12px;flex-wrap:wrap}input{flex:auto;accent-color:#84e4da;min-width:110px}
strong,a{color:#89e7db}b{color:#ffd28c}h2{font-weight:500;font-size:21px;margin:0}
svg{width:100%;height:auto;display:block;margin:auto}output{font:600 15px monospace}
#tree{max-width:630px}#chart{max-width:720px}.scores{display:flex;justify-content:space-around;flex-wrap:wrap;gap:6px}
</style>
<main>
<small>QUANTUM GEOMETRY &nbsp; / &nbsp; 04</small>
<h1>What can seven modes miss?</h1>
<p>Two quantum states agree on every smaller group. Change the number of marked couplings to see which joint measurement first distinguishes the pair.</p>
<label>Marked modes <input id="m" type="range" min="0" max="6" value="6"><output id="size" for="m"></output></label>
<article>
<h2 id="headline"></h2>
<svg id="tree" viewBox="0 0 640 186" role="img" aria-label="Local Pauli measurements combined into a joint product"></svg>
<p id="explain"></p>
<p>Read each axis on the same preparation. Multiply the outcomes up the tree and average the final product across preparations. Averaging each branch first loses the distinction.</p>
</article>
<article>
<h2>One sender, one receiver</h2>
<p>Signed response to the two possible messages. Dots are measured in the simulation. Lines guide the eye.</p>
<svg id="chart" viewBox="0 0 650 235" role="img" aria-label="Two signed responses at nine sampled times"></svg>
<label>Read time <input id="t" type="range" min="0" max="8" value="8"><output id="time" for="t"></output></label>
<p>Best chance of decoding a single Z reading with the sign known</p>
<div class="scores" aria-live="polite"><strong id="plus"></strong><b id="minus"></b></div>
<p id="control"></p>
</article>
<p>The tree shows a correlation order. The physical location of each mode is unspecified. Each leaf also has a partner used in preparation, omitted here.</p>
<a href="HIERARCHY.md">Proof and fixed-size limits</a> \xb7 <a href="hierarchy.json">Ledger</a> \xb7 <a href="orientation.html">Previous test</a>
</main>
<script>
const panel=DATASET, get=id=>document.getElementById(id);
const times=['0','\u03c0/4','\u03c0/2','3\u03c0/4','\u03c0','5\u03c0/4','3\u03c0/2','7\u03c0/4','2\u03c0'];
const colors=['#89e7db','#ffd28c'];
const line=(x,y,u,v,c)=>'<path d="M'+x+' '+y+' L'+u+' '+v+'" stroke="'+c+'" stroke-width="2"/>';
const label=(x,y,s,c='#c0d0de')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="middle" font-size="18">'+s+'</text>';
function draw(){
 const m=+get('m').value,t=+get('t').value,d=panel[m],r=d.order;
 get('size').textContent=m+' of '+d.n+' modes';
 get('headline').textContent='Identical through order '+(r-1)+' \xb7 distinct at order '+r;
 let tree='';
 function branch(lo,hi,y){
  const x=320*(lo+hi)/r;
  if(hi-lo===1){
   const axis=lo<m?'X':lo===m&&m%2?'Y':'Z';
   tree+=line(x,y,x,136,'#61859d')+label(x,155,axis,colors[0])+label(x,179,lo<m?'M'+(lo+1):lo===m?'Send':'Read');
  }else{
   const mid=Math.floor((lo+hi)/2);
   for(const [l,h] of [[lo,mid],[mid,hi]]){const child=branch(l,h,y+36);tree+=line(x,y,child,y+36,'#61859d');}
   tree+='<circle cx="'+x+'" cy="'+y+'" r="12" fill="#254962"/>'+label(x,y+6,'\xd7',y===20?colors[1]:colors[0]);
  }
  return x;
 }
 branch(0,r,20);get('tree').innerHTML=tree;
 const eta=Math.sqrt(m%2?1/(2*r):(1/(r-1)+1/(r+1))/4);
 get('explain').textContent='The joint product differs by '+(2*eta).toFixed(4)+' in expectation. This is one angle that separates these states.';
 const X=k=>52+70*k,Y=a=>109-95*a;
 let chart=line(X(t),10,X(t),205,'#7399b3');
 for(const y of [-1,0,1])chart+=line(44,Y(y),628,Y(y),'#355066')+label(20,Y(y)+6,y);
 times.forEach((s,k)=>chart+=label(X(k),230,s));
 const rows=d.plus_minus_fresh;
 for(const i of [0,1]){
  rows.forEach((row,k)=>{
   const x=X(k),y=Y(row[i]);
   if(k)chart+=line(X(k-1),Y(rows[k-1][i]),x,y,colors[i]);
   chart+='<circle cx="'+x+'" cy="'+y+'" r="'+(k===t?7:4)+'" fill="'+colors[i]+'"/>';
  });
  get(i?'minus':'plus').textContent=(i?'State \u2212   ':'State +   ')+(50+50*Math.abs(rows[t][i])).toFixed(2)+'%';
 }
 get('time').textContent=times[t];get('chart').innerHTML=chart;
 get('control').textContent=m?'Removing the last extra coupling makes the signals agree at all times.':'No extra coupling. Pair data suffice.';
}
get('m').oninput=get('t').oninput=draw;draw();
</script></html>
"""
data = json.loads(Path(__file__).with_name('hierarchy.json').read_text())
out = Path(__file__).with_name('hierarchy.html')
html = page.replace('DATASET', json.dumps(data['witnesses'], separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(html)
elif out.read_text() != html:
    raise SystemExit('Replay differs from the ledger')
else:
    print('Replay matches the ledger')
