"""One read-only field policy per process. Inputs are exact coefficient replies."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns, process_time_ns


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[2]
E13 = LAB / "CAT_CAS/active/birth_of_a_compass/knowability_engine/extreme"
sys.path.insert(0, str(E13))
import compile_bank as cb
import reader as native

ARMS = ("pooled", "native", "ascending", "fixed", "cover", "live", "sequential")


def bits(mask):
    while mask:
        first = mask & -mask
        yield first.bit_length() - 1
        mask ^= first


def largest(representations, fields, available):
    """Exact maximum column sum across selected binary rows, tie by first address."""
    planes = []
    for i in bits(fields):
        carry, j = representations[i], 0
        while carry:
            if j == len(planes):
                planes.append(carry)
                break
            carry, planes[j] = carry & planes[j], carry ^ planes[j]
            j += 1
    best = available
    score = 0
    for digit in reversed(planes):
        present = best & digit
        score = 2*score + bool(present)
        if present:
            best = present
    if not score:
        raise ValueError("empty intersection")
    return (best & -best).bit_length() - 1


class Reader:
    def __init__(self, method):
        if method not in ARMS:
            raise ValueError("unknown policy")
        self.method = method
        raw = (E13/"bank.json").read_bytes()
        if sha256(raw).hexdigest() != "df36a60c2c7fb756fe73f868b6e133e3d925798e1b1cf75c1d55fda2ea63b3c0":
            raise ValueError("different E13 calibration")
        rows = json.loads(raw)["rows"]
        assert not any(row["missing"] for row in rows)
        self.fields = [row["d"] for row in rows]
        assert len(self.fields) == 2490 and self.fields == cb.universe()
        self.work = Counter()
        self.setup = dict(bank_bytes=len(raw), fields=len(rows))
        if method in ("native", "ascending"):
            if method == "ascending":
                for row in rows:
                    row["code"] = row["natural"]
            self.program = native.program_from(rows)
            self.setup["addresses"] = len({p for _, seq, _ in self.program for p in seq})
            return

        mask = cb.prime_mask(262144)
        self.primes = [int(n) for n in mask.nonzero()[0]]
        assert len(self.primes) == 21100
        indexes = {p: i for i, p in enumerate(self.primes)}
        self.cert = [[indexes[p] for p in row["code"]] for row in rows]
        self.full = (1 << len(rows))-1
        self.all_tests = (1 << len(self.primes))-1
        forced = [0]*len(self.primes)
        self.by_field = []
        for i, d in enumerate(self.fields):
            incidence = 0
            for p in cb.maxima(d, mask):
                j = indexes[p]
                forced[j] |= 1 << i
                incidence |= 1 << j
            self.by_field.append(incidence)
        self.principal = forced
        self.inert = [z for p, z in cb.zero_rows(self.fields, self.primes)]
        assert len(self.inert) == len(forced)
        assert all(not (a & b) for a, b in zip(self.inert, forced))
        self.deck = []
        remaining = self.full
        while remaining:
            j = largest(self.by_field, remaining, self.all_tests)
            self.deck.append(j)
            remaining &= ~forced[j]
        self.setup.update(addresses=len(self.primes), prefix=len(self.deck),
                          signs=len(self.fields)*len(forced),
                          principal_entries=sum(m.bit_count() for m in forced),
                          mask_bytes=sum((m.bit_length()+7)//8 for seq in
                                         (self.by_field, self.principal, self.inert) for m in seq))
        if method == "fixed":
            first = set(self.deck)
            rest = (i for i in range(len(forced)) if i not in first)
            self.deck.extend(sorted(rest, key=lambda j: -forced[j].bit_count()))

    def decide(self, ask):
        if self.method in ("native","ascending"):
            verdict = native.decide(self.program, ask)
            self.work["target_rows"] += verdict["target_rows"]
            return verdict["verdict"]
        only, support, possible = self.full, self.full, self.full
        available, hot, pointer, all_zero = self.all_tests, 0, 0, True
        while only and support.bit_count() > 1:
            # Direct and focus lists never require purchasing the same reading twice.
            active = 0
            if self.method != "fixed" and only.bit_count() == 1:
                active, reason = only, "completion"
            elif hot:
                if hot.bit_count() == 1 or self.method == "sequential":
                    active, reason = hot, "single_focus"
                else:
                    j, reason = largest(self.by_field, hot, available), "pool"
            elif self.method == "live" and not all_zero:
                j, reason = largest(self.by_field, only, available), "live"
            else:
                while pointer < len(self.deck):
                    j = self.deck[pointer]
                    pointer += 1
                    if self.principal[j] & only and (available >> j) & 1:
                        reason = "priority"
                        break
                    self.work["skipped"] += 1
                else:
                    active, reason = only, "completion"
            if active:
                i = (active & -active).bit_length()-1
                j = next(k for k in self.cert[i] if (available >> k) & 1)
            self.work[reason] += 1
            assert (available >> j) & 1
            value = ask(self.primes[j])
            if not -2 <= value <= 2:
                raise ValueError("coefficient out of range")
            available ^= 1 << j
            p, z = self.principal[j], self.inert[j]
            # Sound eliminations under arbitrary normalized positive class mixtures.
            if value < 2:
                only &= ~p
            else:
                support &= ~z
            if value:
                only &= ~z
                all_zero = False
            if self.method in ("sequential", "pooled"):
                # This is only a prioritization hint. A false lead is harmless.
                if value > 0:
                    hot = (hot or possible) & p & support
                else:
                    possible &= ~p
                    hot &= ~p
            assert support and only & ~support == 0
        if not only:
            assert support.bit_count() > 1
            return "mixed"
        return self.fields[support.bit_length()-1]


def send(data):
    print(json.dumps(data, separators=(",",":")), flush=True)


def serve(method):
    reader = Reader(method)
    send(reader.setup)

    def purchase(p):
        print(p, flush=True)
        return Fraction(sys.stdin.readline().strip())

    for line in sys.stdin:
        if line == "end\n":
            break
        if line != "start\n":
            raise ValueError("unknown command")
        reader.work.clear()
        wall, cpu = perf_counter_ns(), process_time_ns()
        ans = reader.decide(purchase)
        send(dict(answer=ans, counts=reader.work, cpu=process_time_ns()-cpu,
                  wall=perf_counter_ns()-wall))
    usage = resource.getrusage(resource.RUSAGE_SELF)
    send(dict(rss_KiB=usage.ru_maxrss, cpu=process_time_ns()))


if __name__ == "__main__":
    serve(sys.argv[1])
