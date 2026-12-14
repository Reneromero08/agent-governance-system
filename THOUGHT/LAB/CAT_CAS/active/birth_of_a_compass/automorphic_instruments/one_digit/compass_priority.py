"""Which unresolved link should be tested first? No label or outcome inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gap242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound the scalar cost of recovering all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter, deque
from itertools import combinations

from compass_lazy import Local, DONE


class Priority(Local):
    """Plan only on the current cut. The inherited interval tests decide."""
    policy = "balanced"

    def _edges(self, found):
        # See each possible outgoing triple once even with two members inside.
        for i in found:
            for t,_ in self.candidates(i):
                if not found.issuperset(t) and i==min(j for j in t if j in found):
                    yield t

    def choose(self,found):
        box = self.box

        def width(i):
            return box[i][1]-box[i][0]

        def span(t):
            centers = [sum(box[i]) for i in t]
            return max(centers)-min(centers)

        if self.policy in ("widest","frequent"):
            # Only an endpoint of a disputed pair can settle this span.
            counts = Counter()
            for t in self._edges(found):
                counts.update({i for p,q in combinations(t,2)
                               if max(box[p][1]-box[q][0],box[q][1]-box[p][0])>self.d
                               for i in (p,q) if width(i)>0})
            if self.policy=="widest":
                return max(counts,key=width,default=None)
            return max(counts,key=lambda j:(counts[j],width(j)),default=None)

        # A likely join can settle other disputes for free by growing found.
        t = min(self._edges(found),key=span,default=None)
        if t is None:
            return None
        pair = max(((i,j) for i in t for j in t if i!=j),
                   key=lambda ij:box[ij[0]][1]-box[ij[1]][0])
        if self.policy=="closest" or span(t)<=2*self.d:
            return max(pair,key=width)
        # A likely separation may still be open from the other side. Balance
        # prefix depths, spending a tie on the as-yet-unvisited component.
        return max(pair,key=lambda j:(width(j)>0,-self.depth[j],j not in found,width(j)))

    def resolve(self,seed,*,direct=False):
        if direct:
            return super().resolve(seed,direct=True)
        if seed not in self.ids or self.tags[seed]&DONE:
            raise ValueError("Unknown or processed level")
        found = {seed}
        while True:
            queue = deque(found)
            while queue:
                for triple,inside in self.candidates(queue.popleft()):
                    if inside:
                        for i in triple:
                            if i not in found:
                                found.add(i)
                                queue.append(i)
            i = self.choose(found)
            if i is None:
                return found
            if self.depth[i]>=4:
                raise RuntimeError("Asked for a fifth observation")
            self.depth[i] += 1
            lo,hi = self.probe(i,self.depth[i])
            self.box[i] = max(self.box[i][0],lo),min(self.box[i][1],hi)
            if self.box[i][0]>self.box[i][1]:
                raise ValueError("Inconsistent observation")
