"""Replay the learned switch and inspect predicted neighborhood counts.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B compose_view.py
"""
import json
import sys
from compose import BASE

ledger = json.loads((BASE/'compose.json').read_text())
audit = json.loads((BASE/'compose_audit.json').read_text())
rows = []
for m, v in zip(ledger, audit, strict=True):
    assert m['name'] == v['name']
    rows.append([m['name'], m.get('sizes', []), v['actual'], m['cost']['hops'],
                 m['stop'], v['exact'], m['cost']['reads']])
switch = next(r for r in ledger if r['name'] == 'switch')
assert switch['transitions'] == [[0, 0, 0, 0, 1], [1, 1, 1, 1, 0]]
page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Discovering the hidden switch</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0f1927;color:#f0ede2;font:16px/1.55 system-ui}
main{max-width:910px;margin:auto;padding:clamp(16px,4vw,42px)}
h1,h2{font:normal clamp(31px,5vw,48px)/1.16 Georgia;margin:10px 0}h2{font-size:29px}
p{color:#c1cfdf}strong,small{color:#7ee6ce}section{border-top:1px solid #455666;margin-top:24px;padding-top:14px}
button,select{font:inherit;color:#fff;padding:8px 12px;background:#20394e;border:1px solid #7692a7;border-radius:7px;margin:2px;cursor:pointer;max-width:100%}button:hover{background:#406077}
#board{border-radius:14px;background:#182c40;padding:12px 18px;margin:12px 0}
b{color:#ffc080}svg{width:100%;display:block}#radius{width:min(68vw,320px);accent-color:#88e5c4}
#score{font-size:19px;margin:8px 0}code{color:#b6e6ff;overflow-wrap:anywhere}
</style><main><small>QUANTUM GEOMETRY / 014</small>
<h1>Discovering a hidden switch</h1>
<p>Every exit has the same number on its return link. Two short trips reveal a difference the signs alone cannot show. Travel via any exit, then compare routes 1,0 and 3,2 from your new location.</p>
<div id="buttons"></div><div id="board"><div id="state" aria-live="polite"></div>
<svg viewBox="0 0 540 155" id="image" role="img" aria-label="Two routes with a common start"></svg>
<div id="history"></div></div>
<p>The lines illustrate which destinations coincide. They are not the physical layout. The observer learned these two states, yet its first larger map predicted <b>560</b> places instead of <b>555</b>.</p>
<section><h2>Where does the forecast break?</h2>
<select id="case" aria-label="Network"></select><p>Adjust the distance from the marker. The observer measured through six steps at each example center. The orange counts come from an independent search.</p>
<label>Radius <input type="range" min="6" max="32" value="7" id="radius"></label>
<div id="score" aria-live="polite"></div><svg id="chart" viewBox="0 0 660 122" role="img" aria-label="Forecast and actual reachable sites"></svg>
<div id="detail"></div>
<p>Switch between layer-3 and short-period. Their measured examples and forecasts agree. Short-period wraps sooner, and its site count diverges at step seven. No anonymous network passed the sustained cubic test.</p>
</section></main><script>
const panels=PANELS,law=LAW,$=s=>document.getElementById(s),fmt=x=>x.toLocaleString('en-US');
let mode=0,steps=[];
function move(k){
 if(k<0){steps=[];mode=0}else{steps.push(k);mode=law[mode][k]}
 $('state').innerHTML='<strong>State '+(mode?'B':'A')+'</strong> &nbsp; '+(mode?'Different destinations':'Same destination');
 $('history').innerHTML='Your route &nbsp; <code>'+(steps.join(' ')||'start')+'</code>';
 let y=mode?33:78,z=mode?122:78;
 $('image').innerHTML='<g fill="none" stroke-width="4"><path stroke="#7ee6ce" d="M54 78L254 33L478 '+y+'"/><path stroke="#ffc080" d="M54 78L254 122L478 '+z+'"/></g>'+
 [[54,78],[254,33],[254,122],[478,y],[478,z]].map(([x,v])=>'<circle cx="'+x+'" cy="'+v+'" r="10" fill="#f0ede2"/>').join('')+
 [[145,39,1],[365,23,0],[145,136,3],[365,148,2]].map(([x,v,a])=>'<text x="'+x+'" y="'+v+'" font-size="20" fill="white">'+a+'</text>').join('')
}
function draw(){
 const [name,p,a,h,stop,check,reads]=panels[+$('case').value],r=+$('radius').value,g=p[r-6],v=a[r],m=Math.max(g||0,v);
 $('score').innerHTML=r+' steps &nbsp; '+(g?('Difference of <b>'+fmt(Math.abs(g-v))+'</b>'):'<b>No forecast at this radius</b>');
 $('chart').innerHTML=[g,v].map((x,j)=>'<rect x="0" y="'+(j*56+7)+'" width="'+(405*(x||0)/m)+'" height="34" fill="'+(j?'#ffc080':'#7ee6ce')+'"/><text x="418" y="'+(j*56+32)+'" fill="white" font-size="20">'+(j?'Actual ':r===6?'Measured ':'Forecast ')+(x?fmt(x):'unavailable')+'</text>').join('');
 $('detail').innerHTML='All route connections at radii 7 through 10 &nbsp; <strong>'+check.map(x=>x===null?'no call':x?'exact':'miss').join(' / ')+'</strong><p>Acquisition used '+fmt(reads)+' readings and '+fmt(h)+' hops. Stop reason &nbsp; '+stop+'.</p>'
}
$('buttons').innerHTML=[0,1,2,3,4,-1].map(k=>'<button onclick="move('+k+')">'+(k<0?'Reset':'Exit '+k)+'</button>').join('');
$('case').innerHTML=panels.map(([n],j)=>'<option value="'+j+'">'+n+'</option>').join('');
$('case').value=panels.findIndex(x=>x[0]==='switch');$('case').onchange=draw;$('radius').oninput=draw;move(-1);draw()
</script></html>
"""
out = BASE/'compose.html'
text = page.replace('PANELS', json.dumps(rows)).replace('LAW', json.dumps(switch['transitions']))
if '--write' in sys.argv:
    out.write_text(text)
else:
    assert out.read_text() == text
    print('Display reproduced')
