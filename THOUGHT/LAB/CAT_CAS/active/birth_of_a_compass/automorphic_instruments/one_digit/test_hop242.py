"""Adversarial tests for the sorted triple cut and the on-demand Compass.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_hop242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts by local queries
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import accumulate, chain, combinations, product
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from compass_hop import Tape, Walker
from hop242 import wave_tape, discover, grade_graph, service, blocks, from_rows


def tape_for(xs, first, width):
    tape = Tape(len(xs),first,width)
    for x in xs:
        tape.append(x)
    return tape


def reference(xs, first, width):
    # Small-instance oracle. No contrast sorting, every triple, no cut theorem.
    groups = [{i} for i in range(len(xs))]
    for a,b,c in combinations(range(len(xs)),3):
        abc = xs[a],xs[b],xs[c]
        if c>=first and max(abc)-min(abc)<=width:
            joint = groups[a] | groups[b] | groups[c]
            for i in joint:
                groups[i] = joint
    return groups


class TestHop(TestCase):
    def test_small_exhaustive(self):
        count = 0
        for n in range(1,7):
            for gaps in product(range(3),repeat=n-1):
                ordered = list(accumulate(gaps,initial=0))
                for tags in product((0,1),repeat=n):
                    first = tags.count(0)
                    xs = [ordered[i] for i in sorted(range(n),key=tags.__getitem__)]
                    parts = reference(xs,first,2)
                    tape = tape_for(xs,first,2)
                    with tape.ordered():
                        start = count % n
                        w = Walker(tape)
                        route = list(w.walk(start))
                        self.assertTrue(route[0][0]<=start<=route[0][1])
                        seen = []
                        for lo,hi in route:
                            ids = {tape.level(i) for i in range(lo,hi+1)}
                            self.assertEqual(ids,parts[tape.level(lo)])
                            seen.extend(ids)
                        self.assertEqual(sorted(seen),list(range(n)))
                        self.assertEqual(w.cuts,n-1)
                        self.assertLessEqual(w.tests,2*w.cuts)
                    self.assertEqual([tape.x(i) for i in range(n)],xs)
                    count += 1
        self.assertEqual(count,18662)

    def test_nonlocal_third_and_closed_endpoint(self):
        # Immediate neighbors on both sides of the middle cut are old.
        for x,expected in ((6,True),(7,False)):
            tape = tape_for([0,1,2,3,4,5,x],6,4)
            with tape.ordered():
                self.assertEqual(Walker(tape).crosses(2),expected)
        for first in (0,3):
            with tape_for([0,0,0],first,0).ordered() as tape:
                self.assertEqual(Walker(tape).crosses(0),first==0)

    def test_restore_stop_and_exception(self):
        tape = tape_for([7,3,2,4,8,5,1],4,3)
        saved = tape.words.tobytes()
        word = tape.words[3]
        with tape.ordered():
            self.assertNotEqual(saved,tape.words.tobytes())
            pos = tape.locate(word)
            self.assertEqual(tape.level(pos),3)
            next(Walker(tape).walk(pos))
        self.assertEqual(saved,tape.words.tobytes())
        with self.assertRaisesRegex(RuntimeError,"abort"):
            with tape.ordered():
                next(Walker(tape).walk())
                raise RuntimeError("abort")
        self.assertEqual(saved,tape.words.tobytes())

    def test_saved_inputs_and_restricted_read(self):
        original = Path.read_bytes

        def allowed(path):
            self.assertEqual(path.name, "sample242.json")
            return original(path)

        with patch.object(Path,"read_bytes",allowed), \
             patch("mera242.keep",side_effect=AssertionError), \
             patch("compass_window.windows",side_effect=AssertionError):
            seeds,tape = wave_tape()
            route = discover(tape)
        grade = grade_graph(seeds,tape,route)
        self.assertEqual((grade["starts"],len(grade["sizes"]),len(grade["isolates"])),(76,10,13))
        self.assertEqual((route["cuts"],route["joins"],route["spans"]),(75,53,110))
        self.assertEqual((len(route["false_bridges"]),len(route["missed_crossings"])),(15,4))
        self.assertEqual(route["targeted"],[1,8,14])
        access = from_rows(list(chain.from_iterable(blocks())))
        seen = set()
        chosen = seeds.index("43.067165649")
        group = next(g for g in route["groups"] if chosen in g["ids"])
        saved = tape.words.tobytes()

        def local(i,k):
            self.assertIn(i//2,group["ids"])
            self.assertNotIn((i,k),seen)
            seen.add((i,k))
            return access(i,k)

        out,_ = service(tape,local,False,chosen)
        self.assertEqual((out["cuts"],out["scalars"],out["events"][0]["warnings"]),(12,172,6))
        self.assertEqual(tape.words.tobytes(),saved)
        out,_ = service(tape,lambda *_: self.fail("Read an isolate"),False,grade["isolates"][0])
        self.assertEqual(out["scalars"],0)
        self.assertEqual(tape.words.tobytes(),saved)
