"""Post-run mathematical falsifier. Encode any ordered DAG in peak access.

FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B fork_graph.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from itertools import combinations
from fork import learn
from fork_check import contexts,bounds,verify
from audit_fork import probe


def device(n,label,parents):
    # Every 2-bit label denotes the two switches NOT designated as context.
    full = (1<<n)-1
    assert n>=7 and label.bit_count()==2 and label not in parents
    assert all(a.bit_count()==2 for a in parents)
    return [int((full^x).bit_count()>=2 and (full^x) not in parents and x not in (0,label))
            for x in range(1<<n)]


def possible(n,f):
    # In two dimensions only an alternating face breaks unateness.
    result = set()
    for a,b in combinations(range(n),2):
        i,j = 1<<a,1<<b
        for x in range(1<<n):
            if not x&(i|j) and f[x]==f[x|i|j]!=f[x|i]==f[x|j]:
                break
        else:
            result.add(i|j)
    return result


def certify(n,universe,b,parents):
    values = device(n,b,parents)
    changed = values[:]
    changed[-1] ^= 1
    assert possible(n,values)==universe-{b}
    assert possible(n,changed)==parents
    return values


def replay(n,universe,graph,sequence):
    # Identical controllers in either order. Replan with full truths except
    # the removed one. There is just one setting at width n.
    incoming = []
    prior = set(contexts(n,n-2))
    front = [0]
    paths = {}
    edges = calls = wide = 0
    for b in sequence:
        truth = certify(n,universe,b,graph[b])
        learned,run = learn(n,n-2,probe(truth),front)
        assert learned==truth
        prior,_ = verify(n,n-2,run,prior,truth,bounds(n,n-2,truth))
        front = run['front']
        assert (run['access']<n)==(graph[b]<=set(incoming))
        wide += run['access']==n
        calls += len(run['asked'])
        flipped = truth[:]
        flipped[-1] ^= 1
        rivals = possible(n,flipped)
        linked = [i for i in incoming if run['access']<n and rivals-(set(incoming)-{i})]
        edges += len(linked)
        paths[b] = 1+max((paths[i] for i in linked),default=0)
        incoming.append(b)
    return dict(links=edges,depth=max(paths.values())-1,wide=wide,readings=calls)


def main():
    n = 7
    labels = sorted(contexts(n,2))
    universe = set(labels)
    for b in labels:
        certify(n,universe,b,set())
        for a in universe-{b}:
            certify(n,universe,b,{a})
    print('empty and single-parent identities',len(labels)**2)
    sequence = labels[:-1]
    m = len(sequence)
    for family in ('path','complete','branch'):
        graph = {}
        for j,b in enumerate(sequence):
            if family=='path':
                parents = sequence[max(0,j-1):j]
            elif family=='complete':
                parents = sequence[:j]
            else:
                parents = [sequence[(j-1)//2]] if j else []
            graph[b] = set(parents)
        forward = replay(n,universe,graph,sequence)
        reverse = replay(n,universe,graph,sequence[::-1])
        assert forward['links']==sum(map(len,graph.values()))
        assert forward['depth']==(m-1 if family!='branch' else m.bit_length()-1)
        assert reverse['links']==0
        print(family,'forward',forward,'reverse',reverse)


if __name__=='__main__':
    assert __debug__
    main()
