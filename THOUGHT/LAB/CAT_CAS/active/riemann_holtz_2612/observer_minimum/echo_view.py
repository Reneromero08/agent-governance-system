"""Return-only slope replay with an exact radial counterexample.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B echo_view.py
"""
import json
from pathlib import Path
import sys
from math import comb, log2

PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>What does an echo measure?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0a1621;color:#eaf3fc;font:16px/1.5 system-ui}
main{max-width:910px;margin:auto;padding:clamp(14px,4vw,36px)}small{font:600 12px monospace;letter-spacing:.12em;color:#85e9d9}
h1{font:normal clamp(32px,6vw,50px) Georgia;margin:.3em 0}h2{font-size:20px;margin:0}
p{color:#c4d4e0;margin:.65em 0}article{background:#13293b;padding:clamp(12px,3vw,24px);border-radius:14px;margin:1em 0}
svg{width:100%;display:block;margin:auto}strong,a{color:#89e7db}b{color:#ffd28c}
label,nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}input{flex:auto;min-width:110px;accent-color:#89e7db}
select{color:#eaf4ff;background:#24435b;font:inherit;padding:6px 10px;max-width:100%;border:1px solid #52728a;border-radius:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:12px;margin:1em 0}
.grid div{border-top:1px solid #497087;padding-top:8px}output{font-weight:600}em{display:block;font:normal 26px Georgia;margin:5px 0}
</style>
<main><small>QUANTUM GEOMETRY &nbsp; / &nbsp; 10</small>
<h1>What does an echo measure?</h1>
<p>A probe leaves one station. We record only the time of its first return or that it stayed away through step 512. Can those times tell us how many spatial dimensions surround us?</p>
<article>
<h2>Different surroundings, identical echoes</h2>
<p>Change how often paths split into more stations. Keep the chance of moving inward or outward at each radius fixed. Every tree below gives exactly the same return probabilities.</p>
<label>Radius in links<input id="r" type="range" min="1" max="9" value="6"><output id="radius"></output></label>
<div class="grid" id="balls" aria-live="polite"></div>
<p>Station counts include the origin. Each label gives the exponent of volume growth. These are weighted trees, with the same total reversible weight at a given radius. The radial rule supplies that weight.</p>
</article>
<article>
<h2>Listen without seeing the map</h2>
<nav><label>Signal<select id="case"></select></label></nav>
<p><strong>Inferred exponent</strong> from the first-return law. The shaded band marks 2.75 to 3.25. A pass requires all three rightmost points in the band.</p>
<svg id="plot" viewBox="0 0 720 328" role="img" aria-label="Return exponents over six time windows"></svg>
<div class="grid" id="slopes"></div>
<p id="verdict" aria-live="polite"></p>
<p id="noise"></p>
</article>
<p>Each estimate compares the probabilities of being back at two times, reconstructed from first arrivals for a memoryless walk. A coherent quantum walk needs its phase information for this reconstruction.</p>
<a href="ECHO.md">Proof and tests</a> &middot; <a href="echo_dimension.json">Ledger</a> &middot; <a href="listening.html">Previous experiment</a>
</main>
<script>
const data=DATASET,get=id=>document.getElementById(id);
get('case').innerHTML=data.map((v,i)=>'<option value="'+i+'">'+v.name+'</option>').join('');
get('case').value='0';
function counts(){
 const r=2**(+get('r').value)-1;get('radius').textContent=r;
 get('balls').innerHTML=[1,2,3,4].map(d=>{
  let count=1;
  for(let i=1;i<=r;i++)count+=2**((d-1)*(1+Math.floor(Math.log2(i))));
  return '<div>Growth power '+d+'<em>'+count.toLocaleString('en-US')+'</em>stations</div>';
 }).join('');
}
function tag(x,y,t,a='middle'){return '<text x="'+x+'" y="'+y+'" fill="#bfd4e4" font-size="16" text-anchor="'+a+'">'+t+'</text>'}
function draw(){
 const v=data[+get('case').value],s=v.slopes,top=Math.max(5,Math.ceil(Math.max(...s)));
 const X=i=>80+116*i,Y=x=>268-230*x/top;
 let g='<rect x="390" y="22" width="307" height="246" fill="#1c3648"/><rect x="60" y="'+Y(3.25)+'" width="637" height="'+(Y(2.75)-Y(3.25))+'" fill="#87693b"/>';
 for(let i=0;i<=top;i++)g+='<path d="M60 '+Y(i)+' H697" stroke="#395569"/>'+tag(47,Y(i)+5,i,'end');
 for(let j=0;j<6;j++)g+=tag(X(j),291,(8<<j)+'-'+(16<<j));
 g+=tag(380,319,'Time window in steps');
 g+='<polyline fill="none" points="'+s.map((v,j)=>X(j)+','+Y(v)).join(' ')+'" stroke="#89e7db" stroke-width="3"/>';
 s.forEach((v,j)=>g+='<circle cx="'+X(j)+'" cy="'+Y(v)+'" r="5" fill="#89e7db"/>');
 get('plot').innerHTML=g;
 get('slopes').innerHTML=s.slice(3).map((n,i)=>'<div>'+(64<<i)+' to '+(128<<i)+'<em>'+n.toFixed(3)+'</em></div>').join('');
 get('verdict').innerHTML='<b>'+(v.three?'Pass':'Miss')+'</b> for a sustained exponent near three. '+v.note;
 get('noise').textContent=v.samples===null?'These four cases use one analytic return law.':v.samples+' of 64 synthetic surveys passed the near-three test with one million launches each.';
}
get('case').onchange=draw;get('r').oninput=counts;counts();draw();
</script></html>
"""
out = Path(__file__).with_name('echo.html')
ledger = json.loads(out.with_name('echo_dimension.json').read_text())


def law(t):
    return (comb(2*t+2, t+1)//(t+2))/4**t


curves = [dict(name='All four weighted trees', three=True, samples=None,
               slopes=[-2*log2(law(t*2)/law(t)) for t in ledger['times']],
               note='This same curve fits growth powers 1, 2, 3 and 4.')]
for j, row in enumerate(ledger['cases']):
    if row['arm'] == 'control':
        name = str(row['target'])+'D calibration'
        note = 'The calibration layout was supplied to the simulator only.'
    else:
        name = ('Anonymous' if row['arm'] == 'anonymous' else 'Forced squares')
        name += ' / '+str(row['ports'])+' ports / run '+str(1+j%3)
        note = 'The finite network approaches a uniform return probability at late times.'
    curves.append(dict(name=name, three=row['three'], samples=row['sample_three'],
                       slopes=row['slopes'], note=note))
text = PAGE.replace('DATASET', json.dumps(curves, separators=(',', ':')))
if '--write' in sys.argv:
    out.write_text(text)
elif out.read_text() != text:
    raise SystemExit('Display differs from ledger')
else:
    print('Display matches ledger and radial law')
