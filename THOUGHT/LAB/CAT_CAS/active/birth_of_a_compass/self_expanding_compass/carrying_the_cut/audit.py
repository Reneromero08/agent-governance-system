"""Reopen the sealed proposal and score every distinct cut and family.

FRAME: readout
OFF-FRAME: independent scalar scoring and exhaustive calibration only
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse a learned search on Q57 while carrying all compatible minimum cuts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public unit graphs in software with a supplied interpretation of the wiring
"""
from collections import Counter,defaultdict
import json
import sys

from wiring import (ROOT,Q57,CONSTRUCT,GRAPH_PIN,ORIGINAL_PIN,ARCHIVE_PIN,WEIGHTS,
                    RECEIPT,pinned,require,graph,constructors,groups,queries)
from family import Family
from flow_check import independent,verify_flow
from micro import exhaustive
from carry import KIND,digest,ident,open_record,save,seal,SOURCES

PIN = "01a5df40310b266d0e5901d0306c04d24eaf52ab1ed46e63bbcf2530c54bcac2"
BUILDERS = dict(primary="build_mera_primary_graph",diag="build_mera_disentangler_graph",
                standard="build_standard_feistel_graph")
SECTIONS = dict(primary="topology_a1_mera_primary",diag="topology_a2_mera_disentangler_diagnostic",
                standard="topology_b_standard_feistel")
CONTROLS = ["initial","fewest","restarts","first","recursive"]


def archive(by_query):
    metrics = json.loads(pinned(Q57/"results/q57_metrics.json",ARCHIVE_PIN))
    count = checks = shuffles = 0
    for key,tag,length,rows in groups():
        values = [by_query[key,sites] for sites in rows]
        count += len(values)
        if length is None:
            target = metrics["controls"][tag]["cuts"]
            require(values==target,"Shuffled values "+tag)
            shuffles += len(values)
        else:
            records = metrics[SECTIONS[key[0]]][tag]["per_length"]
            row, = [r for r in records if r["L"]==length]
            expected = [row[x] for x in ("offset_0","min_shift","max_shift","mean_shift")]
            got = [values[0],min(values),max(values),round(sum(values)/len(values),10)]
            require(expected==got,"Shift summaries "+tag)
            checks += 1
    return dict(raw=count,unique=len(by_query),repeats=count-len(by_query),
                lengths=checks,summary_fields=4*checks,shuffled_values=shuffles)


def invalid(fn):
    try:
        fn()
    except ValueError:
        return 1
    raise ValueError("Accepted corruption")


def validate_family(g,sites,row,exact):
    val = verify_flow(g,sites,row)
    family = Family(g,sites,row["flow"])
    canonical = family.canonical()
    require([hex(z) for z in canonical[:2]]==row["pins"],"Altered extrema")
    require((val,canonical)==exact,"Independent mismatch")
    lo,hi,relation = canonical
    free = hi^lo
    conditional = 0
    if free:
        bit = free & -free
        a = family.condition(inside=bit)
        b = family.condition(outside=bit)
        require(a==(lo|relation[0],hi) and b[0]==lo and not b[1]&bit and
                family.condition(inside=bit,outside=bit) is None and
                family.condition()==(lo,hi),"Restriction or rollback")
        conditional = sum(x.bit_count()>1 for x in relation)
    return free.bit_count(),conditional


def main(mode):
    require(mode in ("record","check"),"Bad mode")
    raw = pinned(ROOT/"families.holo",PIN)
    data = open_record(raw,PIN,KIND)
    grid = queries()
    require(raw==seal(data) and data["ancestor"]==WEIGHTS and data["receipt"]==RECEIPT and
            data["graphs"]==GRAPH_PIN and data["grid"]==ident(list(grid)) and
            data["sources"]=={f:digest((ROOT/f).read_bytes()) for f in SOURCES},"Wrong inputs")
    small = exhaustive(data["codes"])
    corrupt = invalid(lambda: open_record(raw.replace(b"query",b"query!",1),PIN,KIND))
    builders = constructors(Q57/"scripts/run_q57_mera_holography.py",ORIGINAL_PIN,BUILDERS)
    pinned(CONSTRUCT,GRAPH_PIN)
    sys.path.insert(0,str(CONSTRUCT.parent))
    from refute_q57_graph import edmonds_karp_min_cut
    graphs = {}
    tally = defaultdict(Counter)
    spans = Counter()
    values = {}
    answers = []
    for i,((key,sites),row) in enumerate(zip(grid,data["rows"],strict=True)):
        kind,n,r = key
        if key not in graphs:
            graphs[key] = builders[kind](n,r)
            require(graphs[key]==graph(*key),"Graph drift")
        g = graphs[key]
        require(row["query"]==i,"Missing row")
        exact = independent(g,sites)
        value = exact[0]
        require(value==edmonds_karp_min_cut(*g,set(sites),n),"Solver disagreement")
        slack,coupled = validate_family(g,sites,row,exact)
        if i==0:
            corrupt += invalid(lambda: validate_family(g,sites,dict(row,flow=["0x0","0x0"]),exact))
            corrupt += invalid(lambda: validate_family(g,sites,dict(row,pins=["0x0","0x0"]),exact))
            corrupt += invalid(lambda: validate_family(g,sites,dict(row,flow=["0x1","0x1"]),exact))
        values[key,sites] = value
        internal,direct = row["base"]
        expected = value-direct+internal
        require(row["bound"]==row["counts"][-1]==expected and max(row["counts"])==expected,
                "Mismatched resource certificate")
        hits = {name:int(count==expected)
                for name,count in zip(CONTROLS,row["counts"],strict=True)}
        gap = {name+"_gap":expected-x for name,x in zip(CONTROLS,row["counts"],strict=True)}
        depth = max(row["hops"][1],default=0)
        spans[depth] += 1
        item = dict(queries=1,ambiguous=int(slack>0),free=slack,linked=int(coupled>0),
                    attempts=row["attempts"],**hits,**gap)
        for label in ("all",kind,grid[key,sites],f"{kind}_{n}_{r}",
                      "interior" if internal else "direct"):
            tally[label].update(item)
        answers.append([value,slack,coupled,depth,ident(exact[1])])
        if (i+1)%1000==0:
            print("verified",i+1,flush=True)
    result = dict(families=PIN,original=ORIGINAL_PIN,archive=ARCHIVE_PIN,
                  comparison=archive(values),graphs=len(graphs),integrity=corrupt,
                  proof=data["proof"],exhaustive=small,parity=data["parity"],
                  controls=CONTROLS,totals=dict(tally),longest_per_query=dict(spans),
                  answers_sha256=ident(answers),success=True)
    print(result["comparison"],result["totals"]["all"],flush=True)
    save("audit.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode(),mode=="record")


if __name__=="__main__":
    main(*sys.argv[1:])
