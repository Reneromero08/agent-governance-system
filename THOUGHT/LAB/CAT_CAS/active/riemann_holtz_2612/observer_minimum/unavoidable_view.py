"""Build or verify the offline comparison of the two geometries.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B unavoidable_view.py
"""
import json
from pathlib import Path

assert __debug__
base = Path(__file__).parent
data = json.loads((base/'unavoidable.json').read_text())
examples = [dict(d=row['d'], **x) for row in data['census'] for x in row['examples']]
assert len(examples) == 13
html = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which changes must leave a trace?</title>
<style>
body{background:#101d27;color:#eef5f1;max-width:960px;margin:auto;padding:4vw;font:17px/1.5 system-ui}
b,small{color:#89e0cc}h1{font:normal clamp(30px,5vw,54px) Georgia;margin:12px 0}
p{max-width:78ch}select{font:inherit;color:inherit;background:#223849;padding:.5em;border:1px solid #668291;border-radius:6px;max-width:100%}
section,nav{display:flex;gap:24px;flex-wrap:wrap}article{flex:1;min-width:min(310px,100%)}
table{border-spacing:3px;width:100%;table-layout:fixed}td,th{text-align:center;padding:7px 0;font-variant-numeric:tabular-nums;border-radius:4px}
th{font-size:.85em;color:#bed1da}td{color:#fff;background:#2e4656}td.far{background:#8ce0cb;color:#123040}
aside{border-left:3px solid #89e0cc;padding:8px 16px;margin:24px 0;background:#192c3a}
h2{font-size:20px}footer{font-size:15px;border-top:1px solid #455863;padding-top:15px}
</style>
<small>OBSERVER MINIMUM &nbsp; / &nbsp; THREE ROUNDS COMPLETE</small>
<h1>Which changes must leave a trace?</h1>
<p>Keep the same possible changes and switch encodings. Can the qubit survive with fewer records? Does the information it needs tell us which changes are close?</p>
<nav><label>Levels and possible changes<br><select id="law"></select></label>
<label>Encoding<br><select id="mode"><option>Minimum record</option><option>Separate every change</option></select></label></nav>
<aside id="cost" aria-live="polite"></aside>
<section><article><h2>Record distance</h2><div id="record"></div>
<p><b>1</b> means perfectly distinguishable. A zero means the same record. Every pair of distinct records is equally far apart.</p></article>
<article><h2>Frequency in the given law</h2><div id="given"></div>
<p>Each cell counts ordered pairs with the same relative action as this pair. These counts stay fixed when the encoding changes.</p></article></section>
<footer id="delay"></footer>
<p><small>13 examples from 232 viable families, grouped by minimum and pair-count profile. Labels identify changes for display only. Bits assume equal independent probabilities. Distances describe information, not physical locations.</small></p>
<script>
const rows = DATA;
const el = id => document.getElementById(id);
el('law').innerHTML = rows.map(x=>'<option>'+x.d+' levels &nbsp; / &nbsp; '+x.family.join(' ')+'</option>').join('');
el('law').selectedIndex = rows.findIndex(x=>x.minimum===3);
function table(labels,matrix,dist){
  const head='<tr><th></th>'+labels.map(x=>'<th>'+x+'</th>').join('')+'</tr>';
  return '<table>'+head+matrix.map((row,i)=>'<tr><th>'+labels[i]+'</th>'+row.map(v=>
    '<td class="'+(dist&&v?'far':'')+'" style="'+(dist?'':'background:hsl(30 50% '+(14+28*v/labels.length)+'%)')+'">'+v+'</td>').join('')+'</tr>').join('')+'</table>';
}
function render(){
  const x=rows[el('law').selectedIndex], labels=x.family, full=el('mode').selectedIndex===1;
  const groups=full?labels.map(v=>[v]):x.classes, r=groups.length;
  const index=v=>groups.findIndex(g=>g.includes(v));
  const distances=labels.map(i=>labels.map(j=>Number(index(i)!==index(j))));
  el('record').innerHTML=table(labels,distances,true);
  el('given').innerHTML=table(labels,x.difference_counts,false);
  el('cost').innerHTML='<b>'+r+' record classes</b> &nbsp; / &nbsp; '+x.minimum+' required &nbsp; / &nbsp; '+Math.log2(r).toFixed(3)+' bits per step<br>'+groups.map(g=>'{'+g.join(', ')+'}').join(' &nbsp; ')+
    '<br>Embedding dimension of the record distances &nbsp; '+(r-1);
  el('delay').textContent='Recovery after each change succeeds. Waiting two changes gives '+x.delayed_actions+' possible actions. '+(x.minimum===1?'A suitable encoding survives the delay.':'No two-level encoding can survive that delay exactly.');
}
el('mode').onchange=el('law').onchange=render;
render();
</script></html>
""".replace('const rows = DATA;', 'const rows = '+json.dumps(examples, separators=(',', ':'))+';')
dest = base/'unavoidable.html'
if dest.exists():
    assert dest.read_text() == html
else:
    with dest.open('x') as f:
        f.write(html)
print('Offline comparison matched all 13 examples.')
