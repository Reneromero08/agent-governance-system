"""Post-run check of the level formula, opposite edges and cost accounting.

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B audit_thatch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from functools import cache
import json

from audit_vantage import ROOT,pack,digest,open_record
from audit_thatch import KIND
from thatch import graphs,bits,run,transpose,programs,color
import thatch_check


def levels(rows):
    @cache
    def height(i):
        return max((height(j)+1 for j in bits(rows[i])),default=0)
    return [height(i) for i in range(len(rows))]


def formula(rows,p):
    height = levels(rows)
    assert all({height[j] for j in bits(r)}==set(range(height[i]))
               for i,r in enumerate(rows))
    top = max(height)
    width = top.bit_length()
    flaw,trace,codes = run(p,rows,width,thatch_check.Counter())
    # For nonorders an earlier stop is possible if fewer bits already work.
    assert flaw is None
    assert codes==[(top-h-1)%(1<<len(trace)) for h in height]
    return codes


def audit():
    assert __debug__
    data = json.loads((ROOT/'thatch_stream.json').read_text())
    packet = (ROOT/'thatch.holo').read_bytes()
    versions = open_record(packet,digest(packet),KIND)['pool']
    p = versions[0]
    assert p==[0,1,8,1,5]
    # A more stringent challenge-removal audit. Show that every candidate
    # fails or succeeds identically on a different available school graph.
    evidence = thatch_check.Counter()
    for event in data['events']:
        r = tuple(event['rows'])
        copy = r+(r[-1],)
        copy = tuple(row|(((row>>(len(r)-1))&1)<<len(r)) for row in copy)
        assert copy in set(graphs(True)) and color(r)==color(copy)
        differences = 0
        for q in programs():
            original = run(q,r,event['limit'],evidence)
            replica = run(q,copy,event['limit'],evidence)
            differences += bool(original[0])!=bool(replica[0])
        assert differences==0
        print('twinned witness',r,copy,'acceptance differences',differences)
    print('clone check costs',evidence)
    count = nontransitive = 0
    for rows in graphs(False):
        heights = levels(rows)
        if all({heights[j] for j in bits(r)}==set(range(heights[i]))
               for i,r in enumerate(rows)):
            formula(rows,p)
            count += 1
            nontransitive += any(rows[j]&~r for r in rows for j in bits(r))
    print('level-complete',count,'including nontransitive',nontransitive)
    same = data['versions']['partitions']
    equivalent = next(q for group in same if p in group for q in group if q!=p)
    assert any(q[0]!=p[0] for q in versions)
    print('same school partition',equivalent)
    clock = thatch_check.Counter()
    wire = {}
    def observed(program,rows,width,stats):
        counts = wire.setdefault(id(stats),thatch_check.Counter())
        jobs = stats['here']
        counts['direct'] += jobs*width
        counts['index'] += jobs*(len(rows)-1).bit_length()
        counts['index_table'] += len(rows)*(len(rows)-1).bit_length()
        counts['states'] += len(rows)
        ans = run(program,rows,width,stats)
        counts['attempt'] += jobs*len(ans[1])
        counts['served'] += jobs*len(ans[1])*int(ans[0] is None)
        bidirected = any(x&y for x,y in zip(rows,transpose(rows)))
        if bidirected:
            assert ans[0] is not None
            clock['two_cycle'] += 1
        else:
            assert ans[2]==formula(rows,p) and ans[0] is None
            clock['exact'] += 1
        return ans
    original = thatch_check.run
    try:
        thatch_check.run = observed
        report = thatch_check.transfer(p)
    finally:
        thatch_check.run = original
    assert digest(pack(report['trace']))==data['trace_hash']
    assert report['totals']==data['totals']
    print('identical transfer trace',clock)
    for name,stats in report['totals'].items():
        print(name,'wire',wire[id(stats)])


if __name__=='__main__':
    audit()
