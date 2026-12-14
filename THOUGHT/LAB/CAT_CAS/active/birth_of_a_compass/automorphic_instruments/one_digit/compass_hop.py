"""Find components of one-dimensional, equal-width triple windows on demand.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh hop242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts by local queries
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from array import array
from bisect import bisect_left
from contextlib import contextmanager


def _sort(a):
    """In-place heapsort. Packed words already break ties by row ID."""
    def sink(i, end):
        while 2*i+1 < end:
            child = 2*i+1
            if child+1 < end and a[child] < a[child+1]:
                child += 1
            if a[child] <= a[i]:
                break
            a[i], a[child] = a[child], a[i]
            i = child

    for i in reversed(range(len(a)//2)):
        sink(i, len(a))
    for end in range(len(a)-1, 0, -1):
        a[0], a[end] = a[end], a[0]
        sink(0, end)


class Tape:
    """One nonnegative integer contrast per ID. New IDs are a suffix."""
    def __init__(self, n, first, width):
        if n < 1 or not 0 <= first <= n or width < 0:
            raise ValueError("Invalid window")
        self.n, self.first, self.width = n, first, width
        self.bits = (n-1).bit_length()
        self.mask = (1 << self.bits)-1
        self.words = array("Q")
        self.active = False

    def append(self, x):
        i = len(self.words)
        if i >= self.n or type(x) is not int or x < 0:
            raise ValueError("Invalid row")
        self.words.append((x << self.bits) | i)

    def level(self, rank):
        return self.words[rank] & self.mask

    def x(self, rank):
        return self.words[rank] >> self.bits

    def locate(self, word):
        """Binary search for a seed word saved before the tape was borrowed."""
        if not self.active:
            raise ValueError("Tape is not ordered")
        i = bisect_left(self.words, word)
        if i == self.n or self.words[i] != word:
            raise ValueError("Unrecognized seed")
        return i

    @contextmanager
    def ordered(self):
        if self.active or len(self.words) != self.n:
            raise ValueError("Incomplete or already in use")
        self.active = True
        try:
            _sort(self.words)
            yield self
        finally:
            # Each word carries its home address, so unwind even on early exit.
            a = self.words
            for i in range(self.n):
                while self.level(i) != i:
                    j = self.level(i)
                    a[i], a[j] = a[j], a[i]
            self.active = False


class Walker:
    """Cursor on a borrowed ordered tape. No edges, triples or visited array."""
    def __init__(self, tape):
        self.t = tape
        self.left = self.right = -1  # last run of earlier rows, open endpoints
        self.cuts = self.joins = self.tests = 0

    def crosses(self, i):
        t = self.t
        if not t.active or not 0 <= i < t.n-1:
            raise ValueError("Cut outside ordered tape")
        self.cuts += 1
        j = i+1
        left, right = i-1, j+1
        if t.level(i) < t.first and t.level(j) < t.first:
            # The witness must then be a new row. Reuse only two cursors.
            if not self.left < i < j < self.right:
                while left >= 0 and t.level(left) < t.first:
                    left -= 1
                while right < t.n and t.level(right) < t.first:
                    right += 1
                self.left, self.right = left, right
            left, right = self.left, self.right
        if left >= 0:
            self.tests += 1
            if t.x(j)-t.x(left) <= t.width:
                self.joins += 1
                return True
        if right < t.n:
            self.tests += 1
            if t.x(right)-t.x(i) <= t.width:
                self.joins += 1
                return True
        return False

    def walk(self, start=0):
        """Start at a contrast rank. Emit inclusive ranges, then wrap once."""
        n = self.t.n
        if not self.t.active or not 0 <= start < n:
            raise ValueError("Bad starting rank")
        lo = hi = start
        while lo and self.crosses(lo-1):
            lo -= 1
        while hi+1 < n and self.crosses(hi):
            hi += 1
        yield lo, hi
        # A failed cut gives the next seed for free. Never retry a boundary.
        for begin, end in ((hi+1, n), (0, lo)):
            i = begin
            while i < end:
                j = i
                while j+1 < end and self.crosses(j):
                    j += 1
                yield i, j
                i = j+1
