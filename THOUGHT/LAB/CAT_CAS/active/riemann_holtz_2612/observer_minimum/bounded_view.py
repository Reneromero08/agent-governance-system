"""Compare the recorded distances in fixed error order. No new runs.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bounded_view.py
"""
import json
from pathlib import Path

base = Path(__file__).parent
rows = json.loads((base/'bounded_records.json').read_text())
html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forced differences, movable neighbors</title>
<style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui;color:#1c3444;background:#f9f7ef;max-width:1080px;margin:0 auto;padding:3vw}
h1{font:normal clamp(32px,5vw,54px)/1.05 Georgia;margin:.35em 0}
p{max-width:78ch}header{letter-spacing:.12em;font-size:.8em;color:#24736b;font-weight:bold}
nav,main{display:flex;flex-wrap:wrap;gap:24px}section{flex:1;min-width:min(330px,100%)}
select{font:inherit;padding:6px;border-radius:6px;color:inherit;background:white;border:1px solid #607380;max-width:100%}
h2{font-size:1.1rem}table{width:100%;table-layout:fixed;border-spacing:2px}
td{padding:0;border-radius:2px}th{font:12px monospace}td div{aspect-ratio:1}
aside{padding:10px 12px;background:#e5ede7;border-left:4px solid #23776e;margin-top:16px}
em{font-style:normal;display:inline-block;padding-right:15px;font-size:14px;margin:8px 0}
i{display:inline-block;width:13px;height:13px;margin-right:6px}footer{border-top:1px solid #91a6aa;margin-top:16px}
</style>
<header>OBSERVER MINIMUM &nbsp; / &nbsp; BANDWIDTH</header>
<h1>Forced differences, movable neighbors</h1>
<p>Each cell compares two possible errors. Read both grids in the same order. Color marks distinct numerical distances, with no physical positions assigned to the errors.</p>
<nav><label>Errors <select id="size"><option>8</option><option>12</option><option selected>16</option></select></label>
<label>Compare with <select id="mode"><option>Swap assignments 1 and 2</option><option>Two bases</option><option>Lift the cap</option><option>Dephase the target</option></select></label></nav>
<aside id="score" aria-live="polite"></aside>
<main><section><h2>Original assignment</h2><div id="a"></div></section><section><h2 id="title"></h2><div id="b"></div></section></main>
<footer><p id="note"></p><p>All entries are trace distances. A value of 1 means perfect distinguishability. Blank cells compare an error with itself. The enlarged color contrast makes small differences visible. The row order is arbitrary.</p></footer>
<script>
const rows=DATA;
const el=id=>document.getElementById(id);
const modes=['reassigned','two_bases','relaxed','dephased'];
function draw(id,t,n){
 const values=t.bins.map(x=>x[0]);
 const color=x=>x===1?'#234966':x===0?'#a0a5ab':values.length===1?'#7971a5':x===values[0]?'#efab52':'#55aa9e';
 let table='<table><tr><th></th>';
 for(let j=0;j<n;j++)table+='<th>'+j+'</th>';
 table+='</tr>';
 for(let i=0;i<n;i++){
   table+='<tr><th>'+i+'</th>';
   for(let j=0;j<n;j++){
     const v=t.distances?t.distances[i][j]:values[0];
     table+=i===j?'<td></td>':'<td style="background:'+color(v)+'" title="'+i+' and '+j+' = '+v+'"><div></div></td>';
   }
   table+='</tr>';
 }
 el(id).innerHTML=table+'</table>'+t.bins.map(([v,c])=>'<em><i style="background:'+color(v)+'"></i>'+v.toFixed(6)+' \xd7 '+c+'</em>').join('');
}
function render(){
 const x=rows[el('size').selectedIndex], i=el('mode').selectedIndex, m=modes[i];
 const y=x.trials[m]||{bins:x[m]};
 draw('a',x.trials.one_basis,x.n);draw('b',y,x.n);
 el('title').textContent=['Reassigned records','Second construction','Full signal capacity','Classical correlation only'][i];
 el('score').textContent='Original cap '+x.capacity+' levels \xb7 Fidelity '+(100*x.fidelity).toFixed(3)+'% \xb7 Guaranteed distance spread above '+(Math.floor(1e6*x.lower_bound)/1e6).toFixed(6)+' under the capped quantum test.';
 el('note').textContent=['Compare row 0 at columns 1 and 2. The closer pair switches, with the same errors, bandwidth and fidelity.',
 'Both arrangements achieve the same fidelity with the same resources. Even the number of distinct distances can change.',
 'Allowing '+x.n+' levels makes equal distances possible at the same imperfect fidelity.',
 'Keeping only classical basis labels removes the need to send a record. This changes the task. Separable probes that still test phase coherence retain the original bound.'][i];
}
el('size').onchange=el('mode').onchange=render;render();
</script></html>
""".replace('const rows=DATA;', 'const rows='+json.dumps(rows, separators=(',', ':'))+';')
path = base/'bounded.html'
if path.exists():
    assert path.read_text() == html
else:
    with path.open('x') as f:
        f.write(html)
print('Distance viewer matches ledger')
