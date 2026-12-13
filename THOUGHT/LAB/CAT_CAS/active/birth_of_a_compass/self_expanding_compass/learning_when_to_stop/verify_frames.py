"""Check routing via actual labels and transport complete branches to the physical family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict how changing coordinates alters the cost of a downstream decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software tasks with a supplied change of coordinates and a delayed request
"""
from collections import Counter

from cost_pilot import check
from continuation_device import code,ident,layout,public
from deployment import Panel,raw_words


class Truth(Panel):
    def __init__(self,spec,r,seed):
        super().__init__(spec,r,seed)
        self.sample = [0]
        self.r = r
        self.s = 1<<r
        self.masks = layout(seed,r)[0]
        self.positions = {code(self.masks,u):j for j,u in enumerate(self.words)}
        self.cal = {}
        source = public(seed,r)
        for p,(_,label) in zip(raw_words(source),source.roles,strict=True):
            a = (p&spec["x"]).bit_count()%2
            b = (p&spec["y"]).bit_count()%2
            check(self.cal.setdefault(label,(a,b))==(a,b),"Ambiguous public class")
        check(len(set(self.cal.values()))==4 and len(self.positions)==4*self.s,"Bad panel")
        self.transports = set()

    def labels(self,task):
        positions = [(self.positions[code(self.masks,x)],self.positions[code(self.masks,y)])
                     for x,y in task["rows"]]
        results = []
        for w in self.devices:
            def value(row,k):
                return self.cal[w.roles[row][1]][k]
            if task["kind"]=="and":
                u,v = positions[0]
                results.append(value(u,0)&value(v,0))
            else:
                results.append(sum((value(u,0)^value(v,1))<<i
                                   for i,(u,v) in enumerate(positions)))
        return results

    def move(self,basis):
        image = []
        for j in range(self.s):
            u = 0
            for i,v in enumerate(basis):
                if j>>i&1:
                    u ^= v
            image.append(u)
        check(len(basis)==self.r and sorted(image)==list(range(self.s)),"Singular move")
        return image

    def certify(self,tree,basis,pin):
        # The prospective tree uses its own frame. Move each action
        # and claim back to the original device, then split on the
        # reply sets computed from the true deployment panels.
        if tuple(basis) in self.transports:
            return
        image = self.move(basis)
        s = self.s
        nodes = tree["nodes"]
        seen = set()
        stack = [(0,self.full,0)]
        terminal = paid = peak = 0
        while stack:
            i,live,depth = stack.pop()
            check(i not in seen,"Repeated node")
            seen.add(i)
            node = nodes[i]
            bits = int(node["family"],16)
            actual = 0
            while bits:
                low = bits&-bits
                j = low.bit_length()-1
                b,a = divmod(j//2,s)
                actual |= 1<<(2*(image[b]*s+image[a])+j%2)
                bits ^= low
            check(actual==live and live,"Frame transfer error")
            if "act" not in node:
                check(live.bit_count()==1 and not terminal&live,"Ambiguous endpoint")
                terminal |= live
                peak = max(peak,depth)
                continue
            paid += live.bit_count()
            d,a,b,t = node["act"]
            act = [image[d],image[a],image[b],t]
            replies = self.replies(act)
            if live&3:
                self.measure(act,0,pin)
            for nxt,group in zip(node["next"],replies,strict=True):
                part = group&live
                check(bool(part)==(nxt is not None),"Missing edge")
                if part:
                    stack.append((nxt,part,depth+1))
        check(len(seen)==len(nodes) and terminal==self.full and
              (paid,peak)==(tree["total"],tree["maximum"]),"Full tree drift")
        self.transports.add(tuple(basis))

    def transformed(self,basis,task,values):
        mapping = self.move(basis)
        mask = (1<<len(task["rows"]))-1
        out = []
        for j in range(self.n):
            b,a = divmod(j,self.s)
            k = values[mapping[a]+self.s*mapping[b]]
            out.extend((k,mask-k))
        return out


def structure(tree):
    # Any family containing both wirings for a particular world
    # cannot authorize a route. Inspect every other internal node.
    r = tree["rank"]
    paired = ((1<<(2*4**r))-1)//3
    freq = Counter()
    for node in tree["nodes"]:
        if "act" not in node:
            continue
        family = int(node["family"],16)
        if family&(family>>1)&paired:
            continue
        check(family.bit_count()==2 and all("act" not in tree["nodes"][j]
              for j in node["next"] if j is not None),"Different kind of early decision")
        j = (family&-family).bit_length()-1
        k = family.bit_length()-1
        diff = (j^k)>>1
        check(j%2==k%2 and diff.bit_count()==1 and diff<1<<r,"Unexpected terminal pair")
        freq[diff] += 2
    return [freq[1<<i] for i in range(r)]


def bound(panel,values,weights):
    # Check translations in both coordinates at every point.
    for i in range(2*panel.r):
        d = 1<<i
        delta = values[0]^values[d]
        if any(y^values[j^d]!=delta for j,y in enumerate(values)):
            return None
    kernel = [d for d in range(panel.s) if values[d]==values[0]]
    k = len(kernel).bit_length()-1
    check(len(kernel)==1<<k,"Invalid kernel")
    # At most k columns from an independent frame can be silent.
    return dict(nullity=k,maximum=sum(sorted(weights,reverse=True)[:k]))


def prices(tree,codes):
    # Independent bottom-up pass, coalescing siblings iff all
    # children return the same answer. Preserve the full tree.
    nodes = tree["nodes"]
    costs = [0]*len(nodes)
    answers = [None]*len(nodes)
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        family = int(node["family"],16)
        if "act" not in node:
            answers[i] = codes[family.bit_length()-1]
            continue
        children = [j for j in node["next"] if j is not None]
        outcomes = {answers[j] for j in children}
        if len(outcomes)==1 and None not in outcomes:
            answers[i] = next(iter(outcomes))
        else:
            costs[i] = family.bit_count()+sum(costs[j] for j in children)
    return costs[0],answers


def coverage(tree,early,late,first,next_answers):
    bill,releases = prices(tree,first)
    released = dict(early["leaves"])
    check(bill==early["paid"] and len(released)==len(early["leaves"]),"Incorrect charge")
    seen = lost = switches = 0
    for i,y in released.items():
        check(releases[i]==y,"Unlicensed answer")
        live = int(tree["nodes"][i]["family"],16)
        check(not live&seen,"Overlapping decisions")
        seen |= live
        lost += live.bit_count()-1
        if live.bit_count()>1:
            switches += live.bit_count()
    check(seen==(1<<len(first))-1 and len(set(next_answers))==len(first),"Incomplete tasks")
    visited = 0
    for i,y in late["answers"]:
        live = int(tree["nodes"][i]["family"],16)
        check(live.bit_count()==1 and not live&visited and
              next_answers[live.bit_length()-1]==y,"Recall error")
        visited |= live
    check(seen==visited and bill+late["paid"]==tree["total"],"Broken continuation")
    return dict(early=bill,resume=late["paid"],restart=bill+tree["total"],
                ambiguous=switches,forget_errors=lost,first=ident(first),second=ident(next_answers))
