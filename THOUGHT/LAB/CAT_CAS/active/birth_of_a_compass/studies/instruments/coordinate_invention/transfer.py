"""Apply the existing wide Compass to frozen packet measurements and raw taps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B invent.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from hashlib import sha256

from device import PUBLIC, bits, require
from range_policy import LOOKS, PARITY, View, blocks, decide, price, verify_candidate
from timescale import encode


class Transfer:
    def __init__(self, lab, branch):
        self.lab = lab
        self.branch = branch
        self.sensor = lab.sensors[branch]
        self.j = lab.info["delay"]
        self.cache = {}
        self.prefix = self.stream(400+10*branch, LOOKS[-1], 1)

    def stream(self, offset, width, count):
        xs, ys = self.lab.draw(offset, width*count, self.j, width, active=True)
        words = self.lab.read(self.sensor.emit(ys, self.lab.rng(offset+3), mixed=True))
        require((self.sensor.sign[words] == ys).all(), "Emission mismatch")
        return xs, words, ys

    def challenge(self, attempt, proposal):
        key = (attempt, *proposal)
        if key not in self.cache:
            h, j = proposal
            offset = (100000000+100000*self.lab.info["index"]+40000*self.branch
                      +16000*attempt+32*(j-1)+4*h)
            self.cache[key] = self.stream(offset, 2*j, blocks(j))
        return self.cache[key]

    @staticmethod
    def decode(stream, measurement):
        xs, words, ys = stream
        observed = ys if measurement is None else measurement[words]
        return list(zip(xs, observed.tolist(), strict=True))

    def evaluate(self, measurement):
        # None is the separate evaluator ceiling, never a learner input.
        readings = self.decode(self.prefix, measurement)
        def buy(n):
            return View(readings[:n])
        def audit(attempt, proposal):
            raw = self.challenge(attempt, proposal)
            return verify_candidate(proposal, self.decode(raw, measurement))
        result = decide("wide", buy, audit)
        return dict(choice=result["choice"], cost=result["read_cost"],
                    discovery=result["discovery"], audit=result["audit_reads"],
                    sha256=sha256(encode(result)).hexdigest())

    def forecast(self, choice, measurement):
        if choice is None:
            return None
        h, d = choice
        offset = 450+10*self.branch
        xs = self.lab.tape.random(offset, 512)
        predictions = {lag: [PARITY[h][xs[t] ^ xs[t+lag]] for t in range(128)] for lag in (d, 1)}
        # Freeze parity predictions before consuming any outcome.
        from range_world import events
        latent = events(self.lab.tape, offset+1, self.j, 512, 1, False)
        trace = self.lab.tape.read(self.lab.info["k"], xs, latent)
        target = [y for _, y in trace]
        words = self.lab.read(self.sensor.emit(target, self.lab.rng(offset+3), mixed=True))
        observed = measurement[words].tolist()
        def tally(signs, lag):
            return sum(int(p == (signs[t] ^ signs[t+lag])) for t, p in enumerate(predictions[lag]))
        return dict(pairs=128, task=tally(target, d), measured=tally(observed, d),
                    one=tally(target, 1), cost=price(trace))

    def run(self, frozen, baseline):
        policies = {"ceiling": self.evaluate(None)}
        for tap in range(8):
            policies["tap"+str(tap)] = self.evaluate((PUBLIC >> tap) & 1)
        if baseline is not None:
            policies["free_zero"] = self.evaluate(bits(baseline))
        prediction = None
        if frozen is not None:
            measurement = bits(frozen)
            policies["learned"] = self.evaluate(measurement)
            prediction = self.forecast(policies["learned"]["choice"], measurement)
        return dict(policies=policies, forecast=prediction)
