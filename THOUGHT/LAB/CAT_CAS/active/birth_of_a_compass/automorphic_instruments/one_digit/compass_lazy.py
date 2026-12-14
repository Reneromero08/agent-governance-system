"""Discover a whole island, or expose exact neighbors to an external walk.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lazy242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import deque
from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations

# These bytes begin as the two catalogue labels. Borrow their unused bits.
NEW, DONE = 1, 2


@contextmanager
def borrow(tags):
    if not tags or any(t not in (0,NEW) for t in tags):
        raise ValueError("Expected a clean old/new column")
    before = sha256(tags).digest()
    try:
        yield tags
    finally:
        for i in range(len(tags)):
            tags[i] &= NEW
        if sha256(tags).digest()!=before:
            raise RuntimeError("Tape changed")


def possible(a,b,d):
    return a[0]-b[1]<=d and b[0]-a[1]<=d


def sure(a,b,d):
    return a[1]-b[0]<=d and b[1]-a[0]<=d


class Directory:
    """Optional one-site postings. Insert once on arrival without sorting."""
    def __init__(self, probe, n, width):
        self.width = width
        self.boxes = []
        self.cells = {}
        for i in range(n):
            lo,hi = probe(i,1)
            self.boxes.append((lo,hi))
            for c in range(lo//width,hi//width+1):
                self.cells.setdefault(c,[]).append(i)

    def near(self, box):
        lo,hi = box
        for c in range(lo//self.width-1,hi//self.width+2):
            yield from self.cells.get(c,())


class Local:
    """All measurements pass through probe(row, prefix length)."""
    def __init__(self, tags, width, probe, directory=None, on_link=None):
        if width<=0 or directory and (directory.width!=width or len(directory.boxes)!=len(tags)):
            raise ValueError("Window mismatch")
        self.tags, self.d, self.probe = tags,width,probe
        self.index = directory
        self.depth, self.box = {}, {}
        self.ids = range(len(tags))
        self.primed = False
        self.first_link = None
        self.on_link = on_link

    def touch(self,i):
        if i not in self.depth:
            self.box[i] = self.index.boxes[i] if self.index else self.probe(i,1)
            self.depth[i] = 1
        return self.box[i]

    def price(self):
        return [len(self.depth),sum(self.depth.values()),sum(k==4 for k in self.depth.values())]

    def refine(self,triple):
        # Resolve an uncertain extreme. A third row strictly inside can wait.
        box = self.box
        a,b = max(((i,j) for i in triple for j in triple if i!=j),
                  key=lambda z:box[z[0]][1]-box[z[1]][0])
        i = max((a,b),key=lambda z:box[z][1]-box[z][0])
        if self.depth[i]>=4 or box[i][0]==box[i][1]:
            raise RuntimeError("Unresolvable edge")
        self.depth[i] += 1
        lo,hi = self.probe(i,self.depth[i])
        lo,hi = max(lo,box[i][0]),min(hi,box[i][1])
        if lo>hi:
            raise ValueError("Inconsistent observation")
        box[i] = lo,hi

    def initial(self,i):
        """Cold start. Look for an early witness, never close an unseen cut."""
        root = self.touch(i)
        nearby = []
        for want in (NEW,0):
            if want==0 and not (self.tags[i]&NEW) and not nearby:
                return  # No new row can pair with this old seed.
            for j in self.ids:
                if i==j or (self.tags[j]&NEW)!=want:
                    continue
                other = self.touch(j)
                if not possible(root,other,self.d):
                    continue
                if self.first_link is None and sure(root,other,self.d):
                    for k in nearby:
                        if (self.tags[i]|self.tags[j]|self.tags[k])&NEW and \
                                sure(root,self.box[k],self.d) and sure(other,self.box[k],self.d):
                            self.first_link = dict(ids=[i,j,k],price=self.price())
                            if self.on_link:
                                self.on_link(self.first_link)
                            break
                nearby.append(j)
        self.primed = True

    def candidates(self,i):
        root = self.touch(i)
        if self.index is not None:
            records = dict.fromkeys(self.index.near(root))
        else:
            if not self.primed:
                self.initial(i)
                if not self.primed:
                    return
            records = self.ids
        nearby = [j for j in records if i!=j and not self.tags[j]&DONE
                  and possible(root,self.touch(j),self.d)]
        for j,k in combinations(nearby,2):
            if not (self.tags[i]|self.tags[j]|self.tags[k])&NEW:
                continue
            a,b = self.box[j],self.box[k]
            if possible(a,b,self.d):
                yield (i,j,k), (sure(root,a,self.d) and sure(root,b,self.d) and sure(a,b,self.d))

    def resolve(self,seed,*,direct=False):
        """Expand proven links. Refine only a possible link leaving the set."""
        if seed not in self.ids or self.tags[seed]&DONE:
            raise ValueError("Seed already served")
        while True:
            found = {seed}
            queue = deque([seed])
            while queue:
                i = queue.popleft()
                for t,inside in self.candidates(i):
                    if inside:
                        for j in t:
                            if j not in found:
                                found.add(j)
                                if not direct:
                                    queue.append(j)
            for i in ((seed,) if direct else found):
                witness = next((t for t,_ in self.candidates(i)
                                if t[1] not in found or t[2] not in found),None)
                if witness is not None:
                    self.refine(witness)
                    break
            else:
                return found

    def hop(self,start):
        """Yield a certified component immediately. Restart by ID, never by x."""
        if start not in self.ids:
            raise ValueError("Unknown starting level")
        for offset in self.ids:
            i = (start+offset)%len(self.tags)
            if self.tags[i]&DONE:
                continue
            group = self.resolve(i)
            for j in group:
                self.tags[j] |= DONE
            yield group
