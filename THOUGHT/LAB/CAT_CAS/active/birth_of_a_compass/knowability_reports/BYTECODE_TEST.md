# Can the Compass add an instruction from raw evidence?

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bytecode.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer of a learned language across anonymous image operators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/035

[Single gate](../../../../_research/gates/compass-counterfactual/035.plan.json).
One census. No pilot, tuning, task replacement, second pivot or automatic successor.

## Information boundary

Only byte rows X and one output y per row enter the synthesizer. No
task IDs, image APIs, geometry, register program, composition template,
transition builder, signed schema, weights or operator names. Every
target starts fresh from the frozen source library. Evaluation data and
the scorer are separate from synthesis. Never feed test scores back.

L0 loads one input byte or 0 or 255. Each instruction subtracts a raw
input or constant from the current register, or the register from that
operand, with flooring at zero. No limit on length. On Boolean corners
the last raw input in any such instruction forces zero for one setting
(255 on the right, zero on the left). Trailing constant instructions
preserve, complement or make constant. A bare load also has a forcing
setting. Thus if every input at either setting still permits both outputs,
L0 fails at every depth. Require the learner to find this witness from
rows and verify every target independently before accepting expansion.

The meta operation is unrestricted reuse of two earlier expressions
as the arguments of the same primitive. No new numerical opcode.
If an anonymous source has the obstruction, enumerate binary expression
trees bottom up by number of subtractions up to five, deduplicating by
raw output vectors. Enumerate all smaller costs before larger ones.
Use the same search for every source in one shared pool. Promote exact
nontrivial solutions, each as a binary macro with formal variables.
Freeze before target access. No manual selection. The search procedure
and permission to branch are supplied. Expansion means the learner
assembles, installs and transfers programs, not invention of hardware.

## Independent teacher and test cases

Source rows are the full black-white corners plus 128 byte pairs from
NumPy default_rng(73910). Take five anonymous raw output arrays from
Pillow ImageChops on L samples, subtract, add, lighter, darker and
difference with defaults. Resolve source ties by enumeration order,
order macros by program syntax. Score source replay also on all 65536
pairs after freezing. Any promoted mismatch invalidates transfer.

Use each registered suffix as the seed for a family. In each family use
two sizes, smaller then larger, and at each size lower then upper
extremum. Exactly these twelve targets are fixed before coding.

- Channel uses two consecutive pixels of two or three channels. Return
  the extremum across channels of the absolute changes.
- Adjacent uses three or four spatial samples. Return the extremum of
  absolute differences of consecutive samples.
- Extrema uses two patches of two or three samples. Return the absolute
  change in the selected extremum between patches.

No such family in the source. All have the L0 obstruction. For any
fixed bit identical bytes yield zero. Opposite pixels or patches, or
alternation along the spatial line, yield 255 and can respect that bit.

For zero-based task j in family seed s use all Boolean corners followed by
128 uniform tuples from default_rng(100*s+j). Draw uint8 with integers
in [0,256). After all programs have been frozen require exact agreement
on every tuple over (0,1,127,254,255), 8192 additional uniform tuples
from default_rng(100*s+j+50000000), and every complete nonoverlapping
tuple of flattened RGB bytes from the following PNGs under birth_of_a_compass
at 7fbf16eeb7599fec7e20f56d2409e0123ae2b289, separately per image.

- rule_recall/example.png
- adaptive_memory/memory.png
- automorphic_instruments/one_digit/BAND_AUDIT242.png

These are byte windows from real images. Do not claim alignment to
photographic scenes or general byte correctness from sampling.

## Fixed search and rivals

Use the same target solver with branching in all synthesis arms.
Include raw leaves and constants. Repeatedly apply all available binary
instructions to ordered pairs of retained expressions. Keep leaves and
up to 64 distinct derived outputs of least sum absolute calibration
error, ties by smaller expanded syntax then stable generation order.
Skip already evaluated operand pairs. Stop at an exact match, fixed
point or cap. Batch evaluation allowed, charge all work including
discarded candidates, no output program over 256 expanded subtractions.
Use 600000 vector subtractions per task, including a quarter of the
rounded-up source cost for each live task. A vector subtraction covers
all fitting rows for that task. Charge all internal macro steps including
repeated use. Report row widths, expanded program sizes, CPU and peak
memory, setup, probes and grading separately. Charge the full source
once per using family. At most 2048 input rows per family including
the five source arrays counted separately. Equality checks and ranking
are ordinary host work. One census of fixed budgets, no restarts.

- Cold deletion also serves as the fixed branching competitor. It can
  make any inlined solution directly, gets the full budget and no source
  charge. Delete every macro, never delete examples or branching.
- Fixed short library gets every nontrivial distinct two-variable
  expression through two subtractions, using a label-free enumeration
  of the same source inputs. Charge construction. No source supervision.
- Analytic fixed interpolation sorts a tuple and integrates the observed
  Boolean corner responses of all upper level sets, scaling by 255.
  It needs no fit subtractions. Count its actual work separately.
- Withhold each promoted macro individually, rerun from scratch under
  the original live charge. Record lost tasks. Controls reverse sample
  order, permute source arrays and discard all names. Require identical
  expanded programs and results. The checker independently interprets
  primitive expressions and validates the L0 witnesses.

Require three or more exact live tasks per family, the registered price
and intervention margins and zero control mismatches. Also require at
least one loss on a single-macro deletion per family to claim specific
macro dependence. Never infer language invention from a win against
the one-register class alone. A stop is final for this experiment.
