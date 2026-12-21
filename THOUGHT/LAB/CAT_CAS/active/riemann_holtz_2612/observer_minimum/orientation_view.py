"""Interactive replay of the registered matched states, with no new sampling.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B orientation_view.py
"""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/'orientation.html'
HTML="""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>The angle between pairs</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0b1723;color:#edf4fc;font:16px/1.52 system-ui}main{max-width:980px;margin:auto;padding:clamp(16px,4vw,44px)}
h1{font:500 clamp(32px,6vw,52px)/1.08 Georgia,serif;margin:14px 0}
small{font:600 12px monospace;text-transform:uppercase;letter-spacing:.12em;color:#83ddce}
p{color:#c1d2df}b,a{color:#86dfce}strong{color:#ffcf8b}
nav{display:flex;gap:9px;flex-wrap:wrap;align-items:center;margin:14px 0}select,button{font:inherit;color:inherit;background:#182f44;border:1px solid #527898;padding:8px;max-width:100%;border-radius:6px;cursor:pointer}
button[aria-pressed=true]{background:#8be2d1;color:#0a2331}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:20px 0}
article{background:#14273a;border-radius:12px;padding:clamp(12px,2vw,20px)}
h2{font-size:18px;margin:0}svg{display:block;width:100%;max-width:340px;margin:auto}
.win{color:#ffcf8b;margin:12px 0 6px;font-size:18px}.row{display:grid;grid-template-columns:16px 1fr 58px;align-items:center;gap:8px;margin:9px 0}.row code{text-align:right}.row i{height:12px;border-radius:2px;background:linear-gradient(90deg,#274057 49.5%,#98b3cb 49.5% 50.5%,#274057 50.5%);position:relative}.row span{position:absolute;height:100%}
#finding{border-left:3px solid #ffcf8b;padding-left:13px}
@media(max-width:610px){.grid{grid-template-columns:1fr}.row{margin:5px 0}svg{max-width:235px}}
</style>
<main><small>Quantum geometry &nbsp; / &nbsp; Third test</small>
<h1>The angle between pairs</h1>
<p>The two states agree on every measurement involving up to three modes, including handedness. Compare the receiver bars as you switch the second coupling on and off. The sender is omitted.</p>
<nav><label for="case">Matched states</label><select id="case"></select><label for="law">Couplings</label><select id="law"><option value="two">Two unequal</option><option value="one">One distinguished</option></select></nav>
<nav><label>Time</label><button>0</button><button>&#960;/6</button><button>&#960;/2</button><button>&#960;</button><button>3&#960;/2</button><button>2&#960;</button></nav>
<p id="setup"></p>
<div class="grid"><article><h2>State +</h2><div id="plus"></div></article><article><h2>State &minus;</h2><div id="minus"></div></article></div>
<p id="finding" aria-live="polite"></p>
<p>Each angle is drawn in its own two-vector plane. Its cosine is the mean product of two pair readings, X on both modes of the first pair and Z on both modes of the second. The angle lives in correlation space. It does not locate the modes in a room.</p>
<p>Signed bars range from &minus;1 to +1. A leftward bar means invert the bit. The largest magnitude gives the best single-read success probability. All times and responses come from the simulation.</p>
<a href="ORIENTATION.md">Proof and limits</a> &middot; <a href="orientation.json">Verified ledger</a>
</main>
<script>
const data=PAYLOAD,get=id=>document.getElementById(id),mode=i=>'ABCDEFGH'[i],buttons=document.querySelectorAll('button');
get('case').innerHTML=data.map((v,i)=>'<option value="'+i+'">'+v[0]+'</option>').join('');
get('case').value='3';let t=2;
function render(){
 const [name,e]=data[+get('case').value],o=e.order,a=mode(o[0]),b=mode(o[1]),i=mode(o[e.sender]),j=mode(o[e.receiver]),two=get('law').value==='two';
 buttons.forEach((btn,k)=>btn.setAttribute('aria-pressed',k===t));
 get('setup').textContent=i+' sends. '+a+' has extra coupling 1. '+b+' has extra coupling '+(two?'1/2.':'0.')+' All pair distances and signed triple readings agree across the two states.';
 function panel(id,index){
   const transfer=o.length===8, first=transfer?a+i:a+b, last=transfer?b+j:i+j;
   const c=e.quartets[index][transfer?1:0],angle=Math.acos(c),dx=104*c,dy=-104*Math.sin(angle);
   const rows=(two?e[id]:e.one)[t].map((v,k)=>[o[k],v]).filter(([k])=>k!==o[e.sender]).sort((x,y)=>x[0]-y[0]);
   const max=Math.max(...rows.map(([k,v])=>Math.abs(v))),wins=rows.filter(([k,v])=>max-Math.abs(v)<1e-9);
   const word=max<1e-9?'No signal':wins.length===1?mode(wins[0][0])+' wins':'Tie';
   const svg='<svg viewBox="0 0 300 164" role="img" aria-label="Pair angle '+(angle*180/Math.PI).toFixed(1)+' degrees"><g transform="translate(128 127)" fill="none" stroke-linecap="round"><path d="M40 0 A40 40 0 0 0 '+40*c+' '+(-40*Math.sin(angle))+'" stroke="#92aabf" stroke-width="2"/><path d="M0 0 L104 0" stroke="#86dfce" stroke-width="4"/><path d="M0 0 L'+dx+' '+dy+'" stroke="#ffcf8b" stroke-width="4"/><circle r="4" fill="#eef5fb"/><g font-size="14"><text x="114" y="5" fill="#86dfce">'+first+'</text><text x="'+dx+'" y="'+(dy-8)+'" text-anchor="middle" fill="#ffcf8b">'+i+j+'</text><text x="0" y="28" fill="#ecf3fd" text-anchor="middle">'+(angle*180/Math.PI).toFixed(1)+'&#176; &nbsp; cosine '+c.toFixed(4)+'</text></g></g></svg>';
   get(id).innerHTML=svg+'<div class="win">'+word+' &middot; '+(50*(1+max)).toFixed(1)+'%</div>'+rows.map(([k,v])=>'<div class="row">'+mode(k)+'<i><span style="left:'+50*(1+Math.min(v,0))+'%;width:'+50*Math.abs(v)+'%;background:'+(v<0?'#ffcf8b':'#86dfce')+'"></span></i><code>'+v.toFixed(4)+'</code></div>').join('');
   return word;
 }
 const p=panel('plus',0),m=panel('minus',1);
 get('finding').textContent=!two?'One distinguished coupling. The two states give identical signals at every tested time.':p!==m?'The winning receivers differ despite identical distances and handedness.':t===0?'No bit is readable away from the sender at the start.':'The winners agree or tie at this time. Individual responses may still differ.';
}
buttons.forEach((b,k)=>b.onclick=()=>{t=k;render()});get('case').onchange=get('law').onchange=render;render();
</script></html>
"""


def document():
    groups=json.loads((HERE/'orientation.json').read_text())['matched']
    data=[]
    for n,rows in groups.items():
        for item in rows:
            e=item['example']
            assert e['kind']=='switch'
            assert e['sender'] not in (0,1) and e['receiver'] not in (0,1,e['sender'])
            title='Eight-mode transfer' if n=='8' else 'Six modes / p = '+str(item['p'])+(
                  ' / real' if item['theta']==0 else ' / oriented')
            data.append([title,e])
    return HTML.replace('PAYLOAD',json.dumps(data,separators=(',',':')))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    if sys.argv[1:]:
        with OUT.open('x') as f:
            f.write(document())
    assert OUT.read_text()==document()
