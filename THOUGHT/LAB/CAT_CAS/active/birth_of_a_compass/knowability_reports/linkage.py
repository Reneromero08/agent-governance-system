"""One relational interpreter and shortest-description learner for both observers.

FRAME: readout
OFF-FRAME: symbol extraction on real static library builds
CARRIER: software_orbit
REPRO: bash linkage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment between observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied graph language, real software readout and no hardware claim
"""
from itertools import product, combinations


# Instructions are (edge mask, scope). A negative mask is a learned call.
# The two output colors project from the other vertex type to the root type.
def color_ids(mask):
    return [j for j in range(4) if mask & (1 << j)]


class Relations:
    def __init__(self, parts, cardinality):
        self.parts = parts
        self.size = cardinality
        self.scopes = [tuple(range(len(parts)))]
        if len(parts) > 1:
            self.scopes += [(j,) for j in range(len(parts))]

    def image(self, active, scope, mask):
        result = set()
        for part in self.scopes[scope]:
            for color in color_ids(mask):
                lookup = self.parts[part][color]
                for vertex in active:
                    result.update(lookup.get(vertex, ()))
        return result

    def evaluate(self, root, program, learned=None):
        body, read = program
        active = {root}
        for code, scope in body:
            operations = learned[0] if code == -1 else [(code, 0)]
            for mask, _ in operations:
                fringe = active
                while fringe:
                    more = self.image(fringe, scope, mask) - active
                    active.update(more)
                    if mask.bit_count() == 1:
                        break
                    fringe = more
        return frozenset(self.image(active, 0, 1 << read))


def programs(scopes, reuse):
    single = [1 << i for i in range(4)]
    pairs = [i | j for i,j in combinations(single,2)]
    moves = list(product(([-1] if reuse else []) + single + pairs, range(scopes)))
    def key(seq):
        return sum(3 if mask > 0 and mask.bit_count() > 1 else 1
                   for mask,_ in seq), len(seq), seq
    candidates = [s for length in (1,2) for s in product(moves, repeat=length)]
    for body in sorted(candidates,key=key):
        for read in (0,1):
            yield body,read


def fit(examples, learned=None, limit=512, flat_audit=False):
    best, quality, trace, first = None, (len(examples)+1,0), [], None
    examined = 0
    for prog in programs(len(examples[0][0].scopes),learned is not None):
        if flat_audit and any(mask.bit_count() > 1 for mask,_ in prog[0]):
            continue
        if examined == limit:
            break
        examined += 1
        wrong = total = 0
        for j,(world,root,gold) in enumerate(examples):
            guess = world.evaluate(root,prog,learned)
            delta = guess ^ gold
            if delta:
                if first is None:
                    first = dict(row=j, missed=sorted(gold-guess), extra=sorted(guess-gold))
                wrong += 1
                total += len(delta)
                if (wrong,total) >= quality:
                    break
        if (wrong,total) < quality:
            best, quality = prog,(wrong,total)
            trace.append(dict(at=examined, errors=quality, program=best))
            if wrong == 0:
                break
    return dict(program=best, errors=quality, examined=examined, first_failure=first, trace=trace)


def shift(program):
    body,read = program
    return ([(((c << 1) & 15) | (c >> 3),s) for c,s in body],(read+1)%4)


def forecast(world,root,model):
    return [world.evaluate(root,program,model['op']) for program in model['rules']]


def features(pair, size):
    a,b = pair
    return [len(a^b)/max(1,len(a|b)),min(len(a),len(b))/size,max(len(a),len(b))/size]


def question(pairs, scores=None):
    gaps = [len(a^b) for a,b in pairs]
    return max(range(len(gaps)),key=lambda j:(bool(gaps[j]), scores[j] if scores else 0,
                                              gaps[j], -j))


def choose(hypotheses,reply):
    return min(range(len(hypotheses)),key=lambda j:len(hypotheses[j]^reply))
