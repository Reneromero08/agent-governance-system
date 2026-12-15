"""Journal actual weight deltas. A page is a separate use of Reader 68's byte.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from base64 import b64encode,b64decode
from collections import Counter
from hashlib import sha256
from zlib import compress,decompress
from source69 import require,OLD,parent
from carrier68 import substrate,load
from play68 import new
from worlds68 import draw


def encode(snapshot):
    return b"".join(bytes.fromhex(snapshot[key]) for key in sorted(snapshot))


def xor(a,b):
    return bytes(x^y for x,y in zip(a,b,strict=True))


class Register:
    def __init__(self):
        self.engine,self.exchange,self.law,_,code,key,_ = load()
        prior,seal = parent.fetch("reader68")
        require(key==seal==OLD and code==(48,48,3,81,3),"lineage")
        self.cfg = substrate.setup()
        self.before = prior["raw"]
        self.old = tuple(prior["words"])
        self.origin = encode(self.before)
        self.store = {}
        self.cost = Counter()
        self.check_parent()
        self.blank,self.erase = substrate.install(self.cfg,self.before,self.old[-1],True)
        require(self.blank==self.cfg[0]["snapshot"] and self.erase==352,"empty")
        self.regression = self.retain()

    def check_parent(self):
        words,reads,_ = substrate.check(self.cfg,self.before)
        require(words==self.old and reads==36,"parent drift")

    def retain(self):
        # Replay the last two actual repairs with the inherited controller.
        case,lock = parent.fetch("repair68")
        require(lock=="b87009618f79890e5f9c16aea2c34f3cd210bd20d7179486f59357adbb9b060f","old test")
        work = Counter()
        for row in case["rows"]:
            W,D,_,a,cost = draw("linked",row["i"])
            deck = list(D)
            for i,perm in row["edits"]:
                deck[i] = tuple(deck[i][v] for v in perm)
            _,first,_ = new(self.engine,(W,deck,10,a,cost),self.exchange,self.law,work)
            require(first==row["first"],"old behavior")
        return dict(work)

    def put(self,words):
        ids = []
        for word in words:
            require(type(word)==int and 0<=word<255,"byte")
            page,write = substrate.install(self.cfg,self.blank,word)
            raw = encode(page)
            name = sha256(raw).hexdigest()
            payload = b64encode(compress(xor(raw,self.origin),9)).decode()
            require(self.store.setdefault(name,payload)==payload,"name")
            blank,n = substrate.install(self.cfg,page,word,True)
            restored,m = substrate.install(self.cfg,blank,self.old[-1])
            require(n==write and m==self.erase and restored==self.before,"restore")
            self.cost.update(writes=1,changed=write,removed=self.erase,
                             reversed=n+m,delta_chars=len(payload),raw_bytes=len(raw))
            ids.append(name)
        return ids

    def get(self,ids):
        out = []
        for name in ids:
            # Only a compressed XOR and the inherited snapshot. No opcode
            # lookup, serialized instruction or practice transcript.
            raw = xor(decompress(b64decode(self.store[name])),self.origin)
            require(sha256(raw).hexdigest()==name,"damaged page")
            page = {}
            i = 0
            for k in sorted(self.before):
                j = i+len(self.before[k])//2
                page[k] = raw[i:j].hex()
                i = j
            words,paid,_ = substrate.check(self.cfg,page)
            require(i==len(raw) and words[:-1]==self.old[:-1],"protected readings")
            self.cost.update(reopened=1,weight_queries=paid,protected=1016)
            out.append(words[-1])
        return out

    def finish(self):
        self.check_parent()
        require(self.regression==self.retain() and encode(self.before)==self.origin,"regression")
        return dict(parent=OLD,original=sha256(self.origin).hexdigest(),regression=self.regression,
                    stream=self.store,charges=dict(self.cost))
