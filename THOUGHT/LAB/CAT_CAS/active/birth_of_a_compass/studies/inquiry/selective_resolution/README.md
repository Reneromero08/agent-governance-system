# Selective Resolution

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_resolution.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate sufficient information from reliable measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact arithmetic with known support and a supplied sum law

A Compass can leave different primes unresolved on different equations.
With honest readings it reconstructed all **1,663,449** sums using
**47.88% fewer exact requests** than resolving every saturated prime.
A single wrong answer can instead point to a different valid equation.
Even all the exact readings together can leave two possible repairs.

[Protocol](PROTOCOL.md) · [Lean proof](Resolution.lean) ·
[FormalGen certificate](verification.json) · [Catalogue](results.json) ·
[Fault tests](faults.json)

## What the observer gets

For a primitive sum $a+b=c$ with $0<a\le b$, record the prime
exponents in each term clipped at a positive integer $k$.
Prime support must be complete. Coprimality puts each present prime in
exactly one term. A coordinate is *saturated* when its exponent reaches
the cap. Buying it reveals the exact exponent, possibly equal to the cap.

Count saturated primes in the three terms as $r_a,r_b,r_c$, with
$r=r_a+r_b+r_c$. Leave the term with the largest count alone (first
in a,b,c order on a tie). Resolve the other two and solve for the third
by addition or subtraction. The public readings determine the entire plan.
There is no answer-dependent search, learning step or catalogue lookup.

$$
Q = r-\max(r_a,r_b,r_c) \le \lfloor 2r/3\rfloor.
$$

This is minimal among strategies that explicitly complete two terms by
buying all their saturated exponents. Other inference rules can do better on
particular sums. A single exact query can require arbitrarily many bits.

## What Lean proves

[Resolution.lean](Resolution.lean) uses the standard library. It represents
a prime channel by the divisibility tests for every power of that prime.
A cap keeps only tests through level $k$. Exact channels keep all levels.

1. **Any two missed primes suffice to force a collision.** For any given
   distinct primes and positive cap, `powers` finds powers
   $B=p^u,C=q^v$ with $C<B<2C$, $q^k\mid B-1$ and
   $p^k\mid C-1$, allowing the two primes to trade roles.
   Repeated residues give the congruences. Repeated integer parts of
   normalized powers give the factor-of-two bound by cancellation.
   No logarithmic approximation enters the proof.
2. Set $g=\gcd(B-1,C-1)$ and
   $(a,b,c)=(B-C,C-1,B-1)/g$. Both $(a,b,c)$ and
   $(a,Bb,Cc)$ are primitive ordered sums. Neither prime divides
   $g$, so the two changed exponents were already saturated.
   `collision` and `noUniform` certify the obstruction.
3. **The fixed-channel criterion is exact.** For all finite supports
   together, a fixed set of exact channels separates all sums if and
   only if it omits at most one prime (`fixedCriterion`). One omitted
   prime can affect only one term, which the other two determine.
   The construction may introduce additional prime divisors. It makes
   no impossibility claim for every particular fixed support.
4. **Selective recovery.** `finiteSupport`, `publicPlan`, `planCost` and
   `adaptiveRecovery` prove coverage, dependence on public data alone,
   the bound and uniqueness given the purchased answers. Count one slot per
   prime on a duplicate-free panel. The Python implementation additionally
   constructs the actual integers.
5. **One substitution.** With a reliable capped prefix, two distinct
   valid complete records cannot differ in just one prime channel.
   The construction attains distance two for *any* chosen pair of
   channels over unrestricted supports. Splicing the two records gives
   an observation one error away from each. `detectOne`, `ambiguousRepair`
   and `noCorrection` prove this diagnostic extension after the stress run.
   The faulty prime is unknown. If its location is supplied, discard the
   reading and use the fixed-channel criterion.

FormalGen checked the declarations in Lean 4.35.0 with only the listed
standard axioms. The numerical counts, costs, software and physical
interpretations are outside that certificate.

## Catalogue run at cap two

The earlier [radical readout](../../geometry/radical_readout/README.md) motivated
the [frozen comparison](PROTOCOL.md). We used the published normalized
S-unit table for the first 16 primes through 53. The panel was already
known during design. Source SHA-256, arithmetic, distinctness, support,
all 16 nested counts and independent clipping by gcd were checked.
The policy sees only public inputs. Its decoding callback has access
only to the answers purchased by that plan.

| Policy | Sums recovered | Exact requests | Gamma reply bits |
| --- | ---: | ---: | ---: |
| Selective | 1,663,449 | 3,764,410 | 9,235,998 |
| All saturated | 1,663,449 | 7,222,238 | 16,949,384 |
| Ascending primes | 1,663,449 | 5,322,720 | 13,904,758 |
| Descending primes | 1,663,449 | 5,063,498 | 9,826,646 |
| Shuffled primes | 1,663,449 | 5,180,193 | 12,152,681 |
| Exact 2 only | 201,527 | 1,251,460 | 4,822,188 |

The ordered controls stop as soon as two terms are determined. The shuffle
uses seed 538090 and a fresh permutation from that stream per row. The
last control buys 2 when saturated and needed, then abstains on 1,461,922
rows where two terms have yet to be completed. All other policies finished
without error. Selective used zero purchases on 90,630 rows and at most
eight on any row in this panel.

The common public record uses three bits per known prime (seven symbols
including absent), or 48 bits per equation. Encode each reply $e$
by the Elias gamma code of $e-k+1$. The selective saving is **45.51%**
on replies and **7.97%** with the public record included (89,081,550
versus 96,794,936 bits). Both sides can derive query IDs from the plan
and the shared seed. These counts exclude transport framing, computation,
storage and sensor calibration. Descending order used fewer reply bits on
358,980 individual rows. Query minimization therefore leaves room to improve the bit cost.

There were 3,025 colliding pairs at cap one, eight at cap two and zero at
cap three. All eight cap-two doublets split on the exact exponent of 2.
With the whole catalogue as a lookup table only 16 rows would need an
extra distinction. The benchmark instead requires reconstruction from
the arithmetic law without that side information. The two success
criteria answer different questions.

## A concrete failure and a diagnostic

At cap two the sums $17+63=80$ and $17+5103=5120$
both have clipped terms $(17,9\cdot7,4\cdot5)$. Their exact
$(v_2,v_3)$ readings are $(4,2)$ and $(10,6)$. The observer
skips the middle term. Replacing 4 by 10 causes it to compute
$5\cdot 2^{10}-17=5103$. Every public check still passes.
With both channels, $(10,2)$ instead gives the inconsistent
$17+63\ne5120$. Changing either coordinate yields a valid repair.

[Faults](faults.py) constructs 12 pairs at caps 1 through 4, chosen
for manageable factorization. At cap two, the 3 and 5 example uses
$B=3^{220}$, $C=5^{150}$ and $g=5368$. Both rows have the
same exact 2 channel. The plan buys 3. This is an explicit counterexample
to a universal 2-only rule. The stress harness checks all factors using
recursive primality witnesses and verifies the exact distance of each pair.

All 24 honest rows decoded correctly. Each plan happened to buy one
of the two differing coordinates. Substitute its twin's answer in each
direction. The following are targeted failures with known ground truth.
They estimate no real-world fault rate.

| Instrument | Correct | Accepted twin | Flagged and abstained |
| --- | ---: | ---: | ---: |
| Honest readings | 24 | 0 | 0 |
| Single substituted reply | 0 | 24 | 0 |
| Substitution plus healthy copy | 0 | 0 | 24 |
| Same fault in both copies | 0 | 24 | 0 |
| Full exact vector with one substitution | 0 | 0 | 24 |

For the separate [broken detector bank](../../geometry/diagnosing_ambiguity/README.md),
the original output was reproduced byte for byte. After each decision the
evaluator used all six healthy ordinary comparisons on known preparations.
Among 384 cases with a missed ordinary distinction, 190 successful signed
interventions had been labeled structural and 194 trials had abstained.
Healthy ordinary measurements separated **384/384**, including every
false structural diagnosis. They separated **0/192** actual complement
pairs. The remaining 384 cases were procedural, distinguishable by
reopening the original ordered display. This audit requires independent
calibration and extra measurements outside the original budget.

## Reproduction

From this directory with the Lab managed disk-backed Scratch environment,
use Python 3.14.4, NumPy 2.3.5, SciPy 1.16.3, SymPy 1.14.0 and the
pinned Lean toolchain. The proofs, 2,511 small coprime sums at four
caps, constructed twins and detector audit can be checked offline.

```sh
python3 -B verify.py --check
python3 -B test_resolution.py -v
python3 -B faults.py --check
```

The full census additionally reads the
[published table](https://bmatschke.github.io/solving-classical-diophantine-equations/s-unit-equation/solutions_2_3_5_7_11_13_17_19_23_29_31_37_41_43_47_53.txt)
by Rafael von Känel and Benjamin Matschke (2014, CC BY-NC 3.0).
The original table remains external. Derived summaries and eight pairs
appear in the saved results. The [protocol](PROTOCOL.md) pins the digest.

```sh
curl --fail --location 'https://bmatschke.github.io/solving-classical-diophantine-equations/s-unit-equation/solutions_2_3_5_7_11_13_17_19_23_29_31_37_41_43_47_53.txt' \
  --output "${TMPDIR:?use managed Scratch}/s16.txt"
python3 -B run.py --check --table "$TMPDIR/s16.txt"
```

The shared tape routine transfers input bytes in restored loans (646
blocks for the catalogue). Arbitrary precision integers are decoded
after transfer. Tests check receipt identity and the decoded bytes.

carrier: catalytic_tape
geometry: clipped prime exponents on the ordered primitive sum relation
tape-native loop: borrow, disturb, read, restore, verify, plan and audit
repro: python3 -B test_resolution.py
hardware dependency: none
