"""Integer witnesses for forced starts and for uncertainty about unseen labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reliable242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import combinations,permutations
from functools import lru_cache

from check_gap242 import layouts,variants,check_lower
from check_arrival242 import events, forces
from make_gap242 import extreme
from partial242 import FIRST,WIDTH,ORDER
from peel227 import encoded,digest,need


def edges(xs):
    order = sorted(range(len(xs)),key=xs.__getitem__)
    out = set()
    for p,i in enumerate(order):
        for q in range(p+2,len(order)):
            k = order[q]
            if xs[k]-xs[i]>WIDTH:
                break
            for j in order[p+1:q]:
                if max(i,j,k)>=FIRST:
                    out.add(tuple(sorted((i,j,k))))
    return out


def witness(rows,i,j,price,fixed=None):
    """Common joining triples and a superset of the separating edges."""
    xs = [r.x for r in rows]
    close = abs(xs[i]-xs[j])<=WIDTH
    sign = (1 if xs[i]>xs[j] else -1)*(1 if close else -1)
    arrangements = list(layouts(price))
    if fixed is not None:
        need(sum(fixed)==price-1,"Mask budget drift")
        arrangements = [tuple(sum(1<<s for s in ORDER[:k]) for k in fixed)]
    left = [extreme(rows[i],m,sign) for m in sorted({a for a,b in arrangements})]
    right = [extreme(rows[j],m,-sign) for m in sorted({b for a,b in arrangements})]
    lo,hi = variants(rows[i],left),variants(rows[j],right)
    original = edges(xs)
    changed = []
    for a,b in arrangements:
        rival = xs.copy()
        rival[i],rival[j] = lo[a],hi[b]
        if (abs(rival[i]-rival[j])<=WIDTH)==close:
            return None
        changed.append(edges(rival))
    joined,separate = (original,set.union(*changed)) if close else (set.intersection(*changed),original)
    shared = [t for t in sorted(joined) if i in t and j in t]
    if not shared:
        return None
    return shared,separate,dict(pair=(i,j),price=price,layouts=len(arrangements),
                                hash=digest(encoded([left,right])))


def disconnected(i,j,present,links):
    # An outside ID can be present at any time. Give every such ID to
    # the rival needing separation. Only the specified missing IDs stay out.
    reachable = {i}
    while True:
        was = len(reachable)
        for t in links:
            if not reachable.isdisjoint(t) and present.issuperset(t):
                reachable.update(t)
        if j in reachable:
            return False
        if was==len(reachable):
            return True


def blockers(rows,block,hidden,spent,locked):
    """At the final floor, one extra sample on these pairs is unaffordable."""
    target = set()
    for t in hidden:
        ordered = sorted(t,key=lambda i:rows[i].x)
        target.add(tuple(sorted([ordered[0],ordered[-1]])))
    blockers = []
    for i,j in sorted(target):
        # The largest possible allocation on an endpoint in a paid final
        # pair is its pair price less one. The endpoints have distinct mates.
        need(spent.get(i,(None,))[0]!=j,"Already a charged pair")
        limit = tuple(min(4,spent[r][1]-1) if r in spent else 1 for r in (i,j))
        found = witness(rows,i,j,1+sum(limit),limit if locked else None)
        if found is not None:
            shared,links,meta = found
            relevant = [t for t in shared if set(t).issubset(block)]
            if relevant:
                blockers.append((i,j,relevant,links,meta))
    return blockers


def trapped(rows,block,hidden,spent,locked=False):
    rules = blockers(rows,block,hidden,spent,locked)
    outside = set(range(len(rows)))-set(block)
    # If no path survives even with all outside interleavings relaxed,
    # no full arrival schedule can have cost equal to the final floor.
    @lru_cache(None)
    def possible(active):
        for i,j,shared,links,_ in rules:
            if any(active.issuperset(t) for t in shared) and disconnected(i,j,active|outside,links):
                return False
        if len(active)==len(block):
            return True
        return any(possible(active|{k}) for k in block if k not in active)
    stuck = [pair for pair in combinations(block,2) if not possible(frozenset(pair))]
    return dict(block=block,stuck=stuck,states=possible.cache_info().misses,
                witnesses=[meta for *_,meta in rules])


def hidden_labels(rows,proof,spent):
    """A schedule obstruction when each unread role is exchangeable."""
    _,checks = events(rows,proof)
    # The first event applies whichever of 49,50 is encountered first.
    need({(tuple(sorted(e["present"])),tuple(e["absent"])) for e in checks
          if e["extra"]==4} >= {((3,15,49),(50,)),((3,15,50),(49,))},
         "Missing old-first event")
    # With 11 and 28 absent, the second event needs three more readings.
    i,j,k = 45,61,63
    need(i not in spent and j not in spent,"Paid endpoint reused")
    xs = [r.x for r in rows]
    need(forces(xs,(i,j,k),(11,28)),"Missing new-first connection")
    found = witness(rows,i,j,5)
    need(found is not None,"Missing new-first witnesses")
    shared,links,meta = found
    need((i,j,k) in shared and disconnected(i,j,set(range(len(rows)))-{11,28},links),
         "New-first loss unproved")
    # The restricted relative orders of the two queues are independent.
    old = list(permutations((3,15,11,28)))
    new = list(permutations((45,61,63,49,50)))
    need(max(old[0])<FIRST<=min(new[0]),"Queue mismatch")
    a = sum(set(order[:2])=={3,15} for order in old)
    b = sum(order[-1] in (49,50) for order in new)
    return dict(old=[a,len(old)],new=[b,len(new)],forced=[a*b,len(old)*len(new)],
                additional=meta)


def prove(rows,proof,rules):
    bounds = check_lower(rows,proof)
    spent = {i:(j,z["need"]) for z in proof["final"] for i,j in permutations(z["ids"])}
    result = dict(final=bounds["final"]["lower_bound"],
                  exchangeable=hidden_labels(rows,proof,spent))
    for key,locked in (("fixed",True),("free",False)):
        # Searching only these blocks can miss a lower witness. Every one
        # reported is checked against the entire surrounding catalogue.
        result[key] = [trapped(rows,ids,hidden,spent,locked)
                       for ids,_,hidden,_ in rules if hidden]
    return result


class PrefixAudit:
    """Grade all prefixes with independent nested integer bounds."""
    def __init__(self,rows):
        self.box = []
        for row in rows:
            values = [None,row.bound(1)]
            for d in range(2,5):
                a,b = values[-1]
                c,e = row.bound(d)
                values.append((max(a,c),min(b,e)))
                need(values[-1][0]<=row.x<=values[-1][1],"Bad intersection")
            self.box.append(values)
        self.incident = [[] for _ in rows]
        self.status = lru_cache(None)(self._status)
        for i,j,k in combinations(range(len(rows)),3):
            if k>=FIRST and self._status(i,1,j,1,k,1):
                self.incident[i].append((j,k))
                self.incident[j].append((i,k))
                self.incident[k].append((i,j))

    def _status(self,i,di,j,dj,k,dk):
        boxes = self.box[i][di],self.box[j][dj],self.box[k][dk]
        if max(a for a,b in boxes)-min(b for a,b in boxes)>WIDTH:
            return 0
        if all(max(b-c,d-a)<=WIDTH for (a,b),(c,d) in combinations(boxes,2)):
            return 2
        return 1

    def check(self,log):
        # After a certified prefix the old lower and upper partitions agree.
        # Nested intervals can only add sure edges and remove possible edges.
        # Therefore only triples incident to the new row can change the map.
        depth = [0]*len(self.box)
        parts = {}
        for i,group,calls in log:
            need(i not in parts and calls and calls[0]==(i,1),"Bad arrival")
            for j,k in calls:
                need((j==i or j in parts) and k==depth[j]+1<=4,"Future or repeated site")
                depth[j] = k
            lo,hi = {i},{i}
            for j,k in self.incident[i]:
                if depth[j] and depth[k]:
                    v = self.status(i,depth[i],j,depth[j],k,depth[k])
                    if v:
                        hi.update(parts[j],parts[k])
                    if v==2:
                        lo.update(parts[j],parts[k])
            need(lo==hi==set(group),"Uncertified live prefix")
            for j in lo:
                parts[j] = lo
        need(len(parts)==len(self.box),"Missing rows")
        return sum(depth)
