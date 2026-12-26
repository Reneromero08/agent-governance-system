"""Serialize the frozen job normals and original offsets for arithmetic verification.

FRAME: readout
OFF-FRAME: retrospective numerical audit of archived CatOS precision interventions
CARRIER: software_orbit
REPRO: bash phase_slabs.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a discovered probe gives a coordinate of a shared decision region
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model access for an external audit, no new controller or installed changes
"""
import sys
from phase_slabs import HOME,PINS,Verify,Job,events,pick,sha,json,np


def emit(c):
    # Input subset explicitly excludes every hybrid response, mark and selected patch.
    env = Verify(c)
    state = events(env.a,env.b)
    sections = {}
    for name in ('visible','hidden'):
        v = c[name]
        maps = []
        for j,anchor in v['anchors']:
            q = Job(env.a,env.w[j],env.h[j],state)
            _,k,h,_ = q.inspect(anchor)
            rows = [[r,q.inspect(i)[0][k].item()] for r,(s,i) in enumerate(v['rows']) if j==s]
            maps.append(dict(job=j,anchor=anchor,shear=k//env.a.d_half,column=k%env.a.d_half,
                             weights=h.tolist(),offsets=rows))
        assert sha(np.array([x['weights'] for x in maps]).tobytes())==v['normal_sha']
        sections[name] = maps
    return sections


def manifest(c,summary):
    obj = {k:c[k] for k in ('bank','seed','family','width','k')}
    for name,t in [('visible','visible'),('hidden','later')]:
        obj[name] = dict(rows=[(s,i) for s,i,_ in c[name]['rows']],
                      anchors=[(x['trace']['job'],pick(x['trace'],c['k'])) for x in c[name]['jobs']],
                      normal_sha=summary[t]['normal_sha'])
    return obj


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in ([],['record'])
    src = (HOME/'recast_records.json').read_bytes()
    assert sha(src)==PINS['recast_records.json']
    study = (HOME/'phase_slabs.json').read_bytes()
    assert sha(study)=='f10500b2a880b3fbf8e3a98f5566bf33640aed5427c817b4c70784ce01b7639d'
    results = json.loads(study)['panels']
    out = {}
    for label,p in json.loads(src)['panels'].items():
        for c,u in zip(p['cases'],results[label]['details'],strict=True):
            assert c['seed']==u['seed']
            out[str(c['seed'])] = emit(manifest(c,u))
    buf = json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False).encode()+b'\n'
    path = HOME/'phase_normals.json'
    if sys.argv[1:]:
        with path.open('xb') as f:
            f.write(buf)
    assert path.read_bytes()==buf
    print('Map digest',sha(buf))
