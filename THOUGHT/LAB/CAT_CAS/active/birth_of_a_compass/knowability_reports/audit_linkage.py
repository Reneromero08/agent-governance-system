"""Check the pairs and global definitions via BSD nm input and independent ELF output.

FRAME: readout
OFF-FRAME: symbol extraction on real static library builds
CARRIER: software_orbit
REPRO: bash linkage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment between observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied graph language, real software readout and no hardware claim
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
LIB = Path('/usr/lib/x86_64-linux-gnu')
PANELS = {
    95087: ('lcms2',), 96087: ('uv',), 97087: ('png16','z'),
    98087: ('brotlidec','brotlicommon'), 99087: ('Xext','X11'),
    100087: ('gobject-2.0','glib-2.0'),
}


def require(test):
    if not test:
        raise ValueError('audit failed')


def symbol_key(seed, raw):
    return sha256(str(seed).encode()+b'/'+raw).digest()


def inputs(seed):
    all_names = set()
    roots = set()
    for j,package in enumerate(PANELS[seed]):
        path = LIB/('lib'+package+'.a')
        rows = subprocess.check_output(['/usr/bin/nm','--format=bsd','-g',path]).splitlines()
        per_member = []
        for line in rows:
            if line.endswith(b':'):
                per_member.append([])
            elif line.strip():
                kind,name = line.split()[-2:]
                if kind not in (b'w',b'v',b'?'):
                    all_names.add(name)
                if j==0 and kind==b'T':
                    per_member[-1].append(name)
        roots.update(min(chunk) for chunk in per_member if chunk)
    ordered = sorted(all_names,key=lambda name:symbol_key(seed,name))
    trace = [t.decode() for t in sorted(roots,key=lambda name:symbol_key(seed,name))]
    return {name:i for i,name in enumerate(ordered)}, trace


def observed(path, table):
    out = subprocess.check_output(['/usr/bin/readelf','--wide','-Ws',path])
    answer = set()
    for line in out.splitlines():
        p = line.split()
        if len(p)>=8 and p[4] in (b'GLOBAL',b'WEAK',b'UNIQUE') and p[6]!=b'UND':
            answer.add(table[p[7]])
    return sorted(answer)


def fingerprint(values):
    return sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()


def verify(work):
    data = json.loads((ROOT/'linkage_records.json').read_bytes())
    tracked = set()
    for seed in PANELS:
        names, roots = inputs(seed)
        scene = data['observations'][str(seed)]
        require(scene['roots']==roots[:len(scene['roots'])])
        require(len(scene['roots'])==len(set(scene['roots'])))
        for key,answer in scene['observations'].items():
            file = work/(key+'.o')
            require(observed(file,names)==answer)
            tracked.add(file)
    require(tracked==set(work.glob('*.o')))
    print('Verified',len(tracked),'actual ELF outputs and all root lists.')
    for name,row in data['panels'].items():
        seed = int(name.split('-')[-1])
        start = {99087:3,100087:6}[seed]
        scene = data['observations'][str(seed)]
        obs = scene['observations']
        true = [fingerprint(obs[f'{seed}_{tool}_{i}_{rev}']) for tool in (0,1)
                for i in range(start,start+12) for rev in (0,1)]
        require(true==row['gold'])
        hit = {}
        for arm,pred in row['predictions'].items():
            require(len(pred)==48)
            hit[arm] = {i for i in range(48) if true[i]==pred[i]}
            require(len(hit[arm])==row['totals'][arm])
        lost = hit['candidate'].difference(hit['cold'],hit['shift'],hit['original'])
        require(sorted(lost)==row['rescue'])
        ceiling = sum(max(Counter(true[t*24+r:t*24+24:2]).values())
                      for r in (0,1) for t in (0,1))
        require(ceiling==row['totals']['constant'])
        query = row['choices']['candidate']
        i,k = query['offer']
        require(i < start and k in (0,1))
        ans = [set(obs[f'{seed}_{t}_{i}_{k}']) for t in (0,1)]
        gap = len(ans[0]^ans[1])
        require(gap==query['actual_gap'])
        print(name,scene['roots'][i],k,list(map(len,ans)),gap,'rescued',len(lost))
    # Only compare already selected program syntax. No new training or test run.
    macro = data['source']['decoded'][0]
    require(len(macro)==1 and macro[0][1]==0)
    for program,flat in zip(data['models']['candidate']['rules'],data['ungated_flat']):
        expanded = [[macro[0][0] if c==-1 else c,scope] for c,scope in program[0]]
        require([expanded,program[1]]==flat['program'])
    print('Cold and promoted code agree exactly after inlining.')
    # A post-run counterexample to necessity from the traces alone. An exact
    # sibling fit exists before the cap and is the identical transmitted word.
    # Same compiler, same macro and same examples imply the same search prefix.
    stalled, sibling = data['fits']['cold']
    revised = data['fits']['candidate'][0]
    require(sibling['errors']==[0,0] and revised['errors']==[0,0])
    require(stalled['trace'][-1]['at']==sibling['examined'])
    require(stalled['program']==sibling['program']==data['source']['decoded'])
    depth = sibling['examined']+revised['examined']
    require(depth<=512)
    print('Post-run bound from stored prefixes only:',depth,'rounds with sibling reuse.')


if __name__=='__main__':
    verify(Path(sys.argv[1]))
