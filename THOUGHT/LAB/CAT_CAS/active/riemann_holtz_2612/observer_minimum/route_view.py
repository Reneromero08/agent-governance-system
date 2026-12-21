"""Explore observed equalities and rejected flat predictions.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B route_view.py
"""
import sys
import json
from route import BASE, words

page = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Which routes meet?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101b26;color:#faf2df;font:16px/1.48 system-ui}
main{max-width:910px;margin:auto;padding:clamp(16px,4vw,42px)}
h1,h2{font:normal 44px/1.15 Georgia;margin:10px 0}h2{font-size:28px}
small,strong{color:#8ee8cd}p{color:#c0cfdb}select,button{background:#183247;color:inherit;border:1px solid #7390a6;padding:9px;font:inherit;border-radius:6px;margin:3px 0;max-width:100%}
select,button{cursor:pointer}section{border-top:1px solid #465563;margin-top:20px;padding-top:12px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(205px,1fr));gap:12px}
article{background:#1b2c3c;border-radius:12px;padding:16px}b{color:#ffc680;display:block;font-size:23px;margin-top:6px}
code{color:#ffcf89;font-size:20px}#result{margin-top:12px}#result b{font-size:20px}
svg{width:100%;display:block}#chart{background:#152634;border-radius:10px}
</style><main><small>QUANTUM GEOMETRY / 012</small><h1>Which routes meet?</h1>
<p>Walk two steps, leave one marker and stay there. Compare two routes by following the first, then running the second backwards. If the marker is there, both routes reached the same place. Retrace the test before making the next edit.</p>
<label>Network <select id="network"></select></label>
<button id="swap">Change only the names of the ports</button>
<section><h2>Swap two short blocks</h2>
<p>Digits are local port labels. Repeating the same digit immediately reverses the step. Choose any nontrivial swap.</p>
<select id="edit" aria-label="Two routes"></select>
<div id="result" aria-live="polite"></div></section>
<section><h2>Count places without coordinates</h2>
<p>Each group of routes sharing an endpoint counts once. The amber bars predict those counts using only comparisons through radius three. Green bars are measured. Radii four and five test the prediction.</p>
<div id="chart"></div><div class="cols" id="score"></div><p id="extra"></p></section>
<section><h2>Cost of the full test</h2><div id="cost"></div><p>Travel includes setup, all pairs through five steps, tests at sixteen farther locations, retracing and retrieval. The shorter census gives only the local counts. See EDIT_ROUTE.md for memory, computation and the home detector alternative.</p></section>
</main><script>
const panels=PANELS, $=s=>document.getElementById(s),fmt=n=>n.toLocaleString('en-US');
const card=(s,v)=>'<article>'+s+'<b>'+v+'</b></article>';
function edits(){
 const r=panels[+$('network').value],i=+$('edit').value,[a,b,h]=r.test[i];
 $('result').innerHTML='<article>Insert <code>'+a+' '+b.split('').reverse().join('')+'</code> and check the marker.<b>'+(h?'Hit. Same destination.':'Miss. Different destinations.')+'</b>'+r.swaps[0]+' of '+r.swaps[1]+' swaps work here. Each test costs 16 hops including retracing.</article>';
}
function draw(){
 const r=panels[+$('network').value];
 $('edit').innerHTML=r.test.map(([a,b],j)=>'<option value="'+j+'">'+a.slice(0,2)+' '+a.slice(2)+' vs '+b.slice(0,2)+' '+b.slice(2)+'</option>').join('');
 $('edit').value=0;edits();
 let svg='<svg viewBox="0 0 650 245" role="img" aria-label="Distinct sites at each radius">',top=Math.max(...r.balls,...r.predicted);
 for(let k=0;k<6;k++){
 let x=56+107*k;
 for(let z=0;z<2;z++){
 let n=(z?r.predicted:r.balls)[k],h=170*n/top,c=z?'#ffc680':'#8ee8cd',u=x+(z?20:-20);
 svg+='<rect x="'+(u-16)+'" y="'+(201-h)+'" width="32" height="'+h+'" fill="'+c+'"/><text text-anchor="middle" fill="'+c+'" x="'+u+'" y="'+(193-h)+'">'+n+'</text>'
 }
 svg+='<text text-anchor="middle" x="'+x+'" y="228" fill="#e4e8ef">r = '+k+'</text>';
 }
 $('chart').innerHTML=svg+'</svg>';
 const t=r.scores[1],a=r.scores[2];
 $('score').innerHTML=card('Candidate dimension',r.d+(r.matches?' / fits':' / rejected'))+card('Wrong on longer pairs',fmt(t.fp+t.fn)+' / '+fmt(t.n))+card('Wrong farther away',fmt(a.fp+a.fn)+' / '+fmt(a.n));
 $('extra').textContent='Independent site counts at radii 4, 8, 16 and 32 are '+r.sizes.map(fmt).join(' / ')+'. These checks use the underlying graph and are hidden from the learner.';
 $('cost').innerHTML='The full test takes <strong>'+fmt(r.cost.hops)+' hops</strong> and '+fmt(r.cost.root_pairs+r.cost.transfer_pairs)+' readings. Checking only one representative per known destination for the local census costs '+fmt(r.cost.representatives[1])+' hops.';
 $('swap').hidden=!['recolored','layer-3'].includes(r.name);
 $('swap').textContent=r.name==='recolored'?'Restore original port names':'Change only the names of the ports';
}
$('network').innerHTML=panels.map((r,j)=>'<option value="'+j+'">'+r.name.replace('cal-','Periodic control D=').replace('layer-','Two-layer control D=').replace('recolored','Same D=3, renamed ports')+'</option>').join('');
$('network').value=16;$('network').onchange=draw;$('edit').onchange=edits;
$('swap').onclick=()=>{$('network').value=+$('network').value===16?18:16;draw()};draw()
</script></html>
"""
records = json.loads((BASE/'route.json').read_text())
audits = json.loads((BASE/'route_audit.json').read_text())
for r, check in zip(records, audits, strict=True):
    w = [''.join(map(str, u)) for u in words(r['p'])]
    ids = dict(zip(w, r.pop('classes')))
    r['test'] = [[u, v, ids[u] == ids[v]] for u in w if len(u) == 4
                 and (v := u[2:]+u[:2]) in ids and u < v]
    assert [sum(a[2] for a in r['test']), len(r['test'])] == r['swaps']
    r['sizes'] = [check['balls'][i] for i in [4, 8, 16, 32]]
    r.pop('transfer')
    r.pop('contexts')
out = BASE/'route.html'
text = page.replace('PANELS', json.dumps(records, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
else:
    assert out.read_text() == text
    print('Display reproduced')
