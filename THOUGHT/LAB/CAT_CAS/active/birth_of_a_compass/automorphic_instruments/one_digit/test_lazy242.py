"""Check data isolation, subset certificates, restoration and online arrivals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_lazy242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import accumulate, combinations, product
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from bound235 import load
from compass_lazy import Local,borrow
from lazy242 import index,tags
from partial242 import Archive,Meter,WIDTH,ORDER,envelope
from stream242 import Online


def truth(xs,new,active):
    groups = {i:{i} for i in active}
    neighbors = {i:{i} for i in active}
    for t in combinations(active,3):
        if not any(new[i] for i in t):
            continue
        vals = [xs[i] for i in t]
        if max(vals)-min(vals)>2:
            continue
        joint = set().union(*(groups[i] for i in t))
        for j in joint:
            groups[j] = joint
        for j in t:
            neighbors[j].update(t)
    return groups,neighbors


class TestLazy(TestCase):
    def test_unsorted_all_small(self):
        cases = 0
        for n in range(1,6):
            for gaps in product(range(3),repeat=n-1):
                ordered = list(accumulate(gaps,initial=0))
                xs = ordered[1::2]+ordered[::2][::-1]
                for flags in product((0,1),repeat=n):
                    def probe(i,k):
                        return xs[i]-(4-k),xs[i]+(4-k)
                    seed = cases%n
                    expected,edges = truth(xs,flags,range(n))
                    column = bytearray(flags)
                    with borrow(column):
                        walk = Local(column,2,probe)
                        self.assertEqual(walk.resolve(seed,direct=True),edges[seed])
                        route = list(walk.hop(seed))
                        self.assertEqual(route[0],expected[seed])
                        self.assertCountEqual(route,[g for j,g in expected.items() if j==min(g)])
                    self.assertEqual(tuple(column),flags)
                    with borrow(column):
                        online = Online(column,2,probe)
                        arrivals = []
                        for j in range(n):
                            i = (seed-j)%n
                            arrivals.append(i)
                            online.add(i)
                            self.assertEqual(online.parts,truth(xs,flags,arrivals)[0])
                    self.assertEqual(tuple(column),flags)
                    cases += 1
        self.assertEqual(cases,3110)

    def test_stop_after_first_link(self):
        class Stop(Exception):
            pass
        with Archive() as archive:
            m = Meter(archive.read)
            column = tags(archive.n)
            def on_link(data):
                self.assertEqual((data["ids"],data["price"]),([3,50,49],[9,9,0]))
                raise Stop
            with self.assertRaises(Stop),borrow(column):
                next(Local(column,WIDTH,m.probe,on_link=on_link).hop(3))
            self.assertEqual(len(m.calls),9)
            self.assertEqual(column,tags(archive.n))

    def test_restricted_archive(self):
        # Deny whole packets, graph, estimates and grades during the cold tour.
        original = Path.read_bytes
        def guarded(path):
            self.assertEqual(path.name,"offset242.json")
            return original(path)

        with patch.object(Path,"read_bytes",guarded),Archive() as archive:
            m = Meter(archive.read)
            column = tags(archive.n)
            with borrow(column):
                local = Local(column,WIDTH,m.probe)
                it = local.hop(0)
                self.assertEqual(next(it),{0})
                self.assertEqual(local.price(),[34,34,0])
                self.assertEqual(len(next(it)),13)
                self.assertEqual(local.price(),[76,77,0])
                self.assertEqual(len(list(it)),21)
                self.assertEqual(local.price(),[76,95,2])
            self.assertEqual(column,tags(archive.n))

    def test_cached_query_needs_no_more_samples(self):
        with Archive() as archive:
            directory,headers = index(archive)
            m = Meter(lambda *_: self.fail("Unexpected amplitude"),headers)
            with borrow(tags(archive.n)) as column:
                local = Local(column,WIDTH,m.probe,directory)
                self.assertEqual(next(local.hop(35)),{5,8,17,30,32,34,35,47,52,64,66})
                self.assertEqual(local.price(),[16,16,0])

    def test_counterfactuals(self):
        ledger = load("lazy242.json")
        ref = load("mera242.json")
        xs = ref["x_ticks"]
        self.assertEqual(WIDTH-abs(xs[40]-xs[60]),83254313)
        with Archive() as archive:
            for i in (40,60):
                witnesses = [w for w in ledger["checks"]["witnesses"] if w["level"]==i]
                self.assertCountEqual([w["site"] for w in witnesses],range(4))
                for w in witnesses:
                    data = [archive.read(i,k)[1] for k in range(4)]
                    data[ORDER.index(w["site"])] += w["delta"]
                    x,_ = envelope(ref["seeds"][i],data)
                    self.assertEqual(x,w["ticks"])
                    # Previously attached to 60, earlier level 40 loses ALL
                    # eligible triples, including any alternative third.
                    test = xs.copy()
                    test[i] = x
                    self.assertFalse(any(max(test[40],test[j],test[k])-min(test[40],test[j],test[k])
                                         <=WIDTH for j,k in combinations(range(76),2)
                                         if k>=43 and j!=40))
        self.assertEqual(ledger["checks"]["lower_bound"],82)

    def test_order_change_and_both_controls(self):
        v = load("lazy242.json")
        for arm in ("cold","indexed"):
            item = v["forecasts"][arm]
            self.assertEqual(item["all_tours"],[94,95,96])
            self.assertEqual(item["all_full"],[2,2,2])
        self.assertEqual(v["gen4"]["summary"]["disconnected"]["gen4_rows"],[76,76,76])
        data = load("stream242.json")
        self.assertEqual(data["counts"]["prefixes"],11704)
        self.assertEqual(data["counts"]["last_merges"],[64])
        self.assertEqual(data["cases"]["chronological"]["stale"],14)
        self.assertEqual(data["chronological"]["log"][64]["group"],[5,8,17,30,35,47,52,64])
