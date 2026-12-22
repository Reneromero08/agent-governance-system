# Erasing 3 hides the distinction between scales 23 and 69

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products

Research-Gate: diagnostic mathematical transfer. No tuning. [Forecast](PLAN.md) · [Proof and bounds](PROOF.md) · [Scale theorem](RIGIDITY.md) · [Grade](audit.json).

**The predicted blind spot transferred. The reader also found a more consequential ambiguity.** Two different reflection laws can give exactly the same gas after all multiples of a single prime disappear. Increasing precision or adding more points on the depleted complex plane cannot separate those laws.

## A blind reader on a new family

Move from the [Gaussian Picard pair](../picard_gas_return/RETURN.md) to ideal-class theta series over four imaginary quadratic fields. A split prime above 3 is nonprincipal here. Its **cube** has a generator. Each field gives two conjugate class characters. There are eight shuffled records, four distinct radial traces and eight angular traces. These are [Hecke theta series](https://www.math.mcgill.ca/goren/GS/Thetas.pdf#page=11) with a different completion from Picard. No new black-hole data or synthetic nuisance model enters.

[Source](source.py) generates the two traces using an auxiliary prime other than 3. It drops every norm divisible by 3 before summing. [Reader](infer.py) sees only [gas values](gas.json), with no parameter names or labels. The generator and the forecast know the family. The reader is blind within a specified grammar. This was one local run, with the [plan](PLAN.md) written before data generation, not an externally timestamped registration.

For each trace it challenges 110 integer scales D from 11 to 120, five gamma shifts r from 0 through 4, and signs ±1 in

    Λ(s) = (√D/(2π))^s Γ(s+r) L(s),      Λ(s)=εΛ(1−s).

The reader compares the height signal to its return under y ↦ 1/(Dy). It allows three unknown local coefficients and a bounded infinite tail. It assumes real normalized coefficients, |a(n)|≤n and coprime products at the missing prime. No recurrence is supplied to the initial fit. Only after singleton recovery does it invoke an imaginary quadratic model, including the norm equation and interpretation of the two channels.

### Frozen result

| True D | Radial laws per record | Angular laws by sign of Im χ(P), + then − | Unique pairs | Worst radius for recovered direction or square |
|---:|---:|---:|---:|---:|
| 23 | 3 | 2, 3 | 0/2 | Abstained |
| 59 | 1 | 1, 1 | 2/2 | <1.2·10⁻¹¹ |
| 83 | 1 | 1, 1 | 2/2 | <2.7·10⁻⁹ |
| 107 | 1 | 1, 1 | 2/2 | <1.12·10⁻⁶ |

[Sealed predictions](result.json). All traces retained the correct law and no incorrect gamma shift survived. All eight radial records tied in pairs. The additional order-one twist distinguished the two members in every field. Six of eight records yielded unique independent laws on both channels, recovered the two local powers within 0.03 and excluded their conjugates. Each missing direction here is a cube root of unity, so resolving it separates two possibilities. The two abstentions stay in the score.

The [independent grader](audit.py) enumerated all ideal classes, regenerated all 2,320 point disks using the erased class as a second coordinate system, and checked full spatial inversion at an unused pair of heights per trace. It verified the predicted attenuations even on the abstentions. For D=23 the degree-two angular mean carries −7/729 of the direction sum after removing the mixed product. The radial channel preserves it. Omitting that product fails. Flipping the angular convention swaps the two answers. The proof of the full functional equation uses Poisson summation on the identified lattices. A successful finite fit alone would not prove it.

### The six successes depend on the search boundary

For every source F, the waves F(y)±F(3y) agree with it on all the transmitted coefficients and reflect at **three times its scale**. This is the dilation ambiguity of the [earlier spatial work](../cusp_return/RETURN.md) with an observable effect on inference of the global law.

| Original scale | Scale with an invisible copy | In the search? |
|---:|---:|---|
| 23 | 69 | Yes |
| 59 | 177 | No |
| 83 | 249 | No |
| 107 | 321 | No |

At least one such rival meets the growth bound for each channel. These are legitimate higher-level combinations in the tested reflection model. They need not have the primitive Euler law of the original source. **No unrestricted uniqueness claim survives.** Even sharing the scale across the two channels permits 69 for the first pair. The seven extra entries in the frozen scan count the duplicated radial records separately.

The [general argument](RIGIDITY.md) uses the period of the quotient of two completions that differ at only one prime. With the specified gamma family and equality of the infinite depleted gas, losing p permits only scales D p^m. The quotient is forced to be rational in p^(1/2−s). This leaves a clean target for the [Canon question about two observers](file:///home/reneshizzle/Documents/Shizzle/AGI/AGS/CAT_CAS/Core/Canon/The%20Final%20Polytope.md). Can observers losing different primes separately recover the common scale by exchanging only candidate laws, without passing coefficients?

### After the test

[Additional calculation](extra.py) · [Conditional results and probe predictions](extra.json). Imposing an inverse quadratic local factor with unknown determinant makes the three recovered coefficients satisfy one more equation. It rejects every extra hit, yielding 8/8 **conditionally**. The same calculation predicts one unmasked real ratio at s=16 could separate the surviving scales with absolute error 10⁻⁸. No extra measurement was taken. A future experiment must challenge this prospectively, with a scale range that includes the dilations of every input, and include higher-level sources as possible truths.

## Access and cost

Each string of 145 complex readings is at s=16+it for integer t from 0 to 144 with error at most 10⁻⁴⁰. The second channel was loaded in the same file and its use gated in code by repeated radial records. Every record paid for both channels. A fixed policy costs the same here. The computation reuses duplicate radial solves, leaving 13,200 distinct trace-law tests. No adaptive efficiency claim. The Python file audit hook rejects a class-key read in the inference process. This is a code-level guard, not process isolation. [Key](key.json) and outputs are public for replay. The author knew the family and designed both implementations. The delegate skill could not allocate managed Scratch on this automatic turn. No independent OpenCode or proof-assistant review ran.

With python-flint 0.9.0 beside these files, the checked replay took 9.70 s and 34,996 KiB peak on one numerical thread.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for s in source infer extra audit; do
      taskset -c 8-11 nice -n 14 python -B -O -W error "$s.py" --check || exit 1
    done

Carrier: software_orbit
Geometry: one erased Euler coordinate changes the visible reflection scale
Tape-native loop: compare candidate laws, solve local constraints and deliberately abstain on ties
Repro: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
Hardware dependency: none
