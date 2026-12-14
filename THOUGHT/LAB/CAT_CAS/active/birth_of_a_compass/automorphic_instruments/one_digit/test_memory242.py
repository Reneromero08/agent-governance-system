"""Check mask acquisition, the two encodings, and altered identity bindings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_memory242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import combinations,permutations
from math import comb,perm
from pathlib import Path
from random import Random
from unittest import TestCase
from unittest.mock import patch

from arrival242 import fixed,price
from bound235 import load
from check_reliable242 import PrefixAudit
from check_gap242 import read_rows
from compass_reliable import Planner,run_live
from learn_prior242 import anonymous,binding,relabel,shared_word,unpack_word,vetoes
from memory242 import PACKET,families,train
from partial242 import Archive,FIRST
from peel227 import HERE,digest
from prior_codec242 import (acquire,encode,decode,count,rank_shape,unrank_shape,
                            rank_set,unrank_set,rank_order,unrank_order)
from reliable242 import choose_second,ring


class Memory(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = (HERE/PACKET).read_bytes()
        cls.rules = decode(76,cls.data)
        cls.report = load("memory242.json")
        with Archive() as a:
            cls.audit = PrefixAudit(read_rows(a))

    def test_no_extra_spectral_queries(self):
        paid = []
        with Archive() as a,patch.object(Path,"read_bytes",side_effect=AssertionError("File")):
            original = a.read
            def measured(i,k):
                paid.append((i,k))
                return original(i,k)
            a.read = measured
            log,_,mask,_,_,_,packet,_ = train(a)
        self.assertEqual(packet,self.data)
        self.assertEqual(len(paid),109)
        self.assertEqual(len(set(paid)),109)
        self.assertEqual(self.audit.check(log),109)
        self.assertEqual(sorted(mask),self.report["mask"])

    def test_sparse_reacquisition(self):
        mask = unrank_set(76,34,self.report["mask_rank"])
        self.assertEqual(mask,self.report["mask"])
        seen = []
        def limited(i,k):
            self.assertEqual(k,0)
            self.assertIn(i,mask)
            seen.append(i)
            return a.read(i,k)
        with Archive() as a,patch.object(Path,"read_bytes",side_effect=AssertionError("Peek")):
            data,stats = encode(a.n,acquire(a.n,limited,mask))
        self.assertEqual(seen,mask)
        self.assertEqual(data,self.data)
        self.assertEqual(stats["bits"],311)
        self.assertEqual((comb(76,34)-1).bit_length(),72)

    def test_packet_without_history(self):
        self.assertEqual(len(self.data),39)
        self.assertEqual(self.report["packet"],digest(self.data))
        with Archive() as a,patch.object(Path,"read_bytes",side_effect=AssertionError("Peek")):
            planner = Planner(decode(a.n,self.data))
            for i,j in [(6,49),(3,15),(0,1),(75,0),(9,67)]:
                req = [i]+[k for k in ring(a.n,j,1) if k!=i]
                order,skip = choose_second(req,planner)
                self.assertEqual(order[:2],[i,req[1+skip]])
                self.assertEqual(bool(skip),tuple(sorted((i,j))) in vetoes(self.rules))
                log = run_live(a.n,a.read,fixed(order),True)
                self.assertEqual(self.audit.check(log),94)
                self.assertEqual(price(log),94)

    def test_code_boundaries(self):
        for k in range(1,7):
            for ids in combinations(range(6),k):
                self.assertEqual(unrank_set(6,k,rank_set(6,ids)),list(ids))
            for ids in permutations(range(6),k):
                self.assertEqual(unrank_order(6,k,rank_order(6,ids)),list(ids))
            for r in range(count(k)):
                self.assertEqual(rank_shape(unrank_shape(k,r)),r)
        for data in (self.data[:-1],self.data+b"\x00",self.data[:-1]+bytes([self.data[-1]^1])):
            with self.assertRaises(ValueError):
                decode(76,data)

    def test_shared_shape_permutations(self):
        template,names = anonymous(self.rules)
        limit = binding(76,template)["policy"]
        self.assertEqual((limit["bits"],limit["symmetries"]),(160,16))
        self.assertEqual(limit["states"]*16,perm(43,15)*perm(33,19))
        rng = Random(242)
        for trial in range(5):
            if trial:
                order = rng.sample(range(FIRST),FIRST)+rng.sample(range(FIRST,76),76-FIRST)
                names = {i:order[j] for i,j in names.items()}
            word = shared_word(76,template,names)
            if trial==0:
                self.assertEqual(word.to_bytes(20,"big").hex(),self.report["capacity"]["binding_hex"])
            self.assertEqual(families(unpack_word(76,template,word)),families(relabel(template,names)))
        with self.assertRaises(ValueError):
            unpack_word(76,template,limit["states"])

    def test_swaps_and_veto(self):
        cap = binding(76,self.rules)
        identity = dict(enumerate(range(76)))
        def swap(i,j):
            return relabel(self.rules,{**identity,i:j,j:i})
        for i,j in cap["swaps"]:
            self.assertEqual(families(swap(i,j)),families(self.rules))
        self.assertNotEqual(families(swap(44,56)),families(self.rules))
        self.assertEqual(cap["veto"]["states"]*8,perm(43,7)*perm(33,8))
        self.assertEqual(cap["veto"]["bits"],74)

    def test_support_and_replays(self):
        v = self.report
        self.assertEqual(v["minimum"],34)
        self.assertEqual(sum(len(b["base"]) for b in v["lower"]),30)
        self.assertEqual(sum(t["extra"] for t in v["upper"]["residual"]),18)
        self.assertEqual(v["prices"],{"pairs":{"94":5700},"renamed":{"94":152},"ring":{"94":152}})
        self.assertEqual(v["postponed"]["pairs"],{"0":5676,"1":23,"2":1})
        self.assertEqual(v["prefixes"],6004*76)
        self.assertEqual(v["gas"],load("gap242.json")["gas"])
