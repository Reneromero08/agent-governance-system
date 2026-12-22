# Fulcrum · can the Compass generate a confidence intervention from a frozen head?

FRAME: readout
OFF-FRAME: counterfactual activation patches at two frozen Eigen Buddy R3 vocabulary heads
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_fulcrum.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use responses to synthesize an intervention outside the original attainable set
BRANCH_STATUS: OPEN
OFF_MOONSHOT: instructed token control with oracle targets, no language learning or hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/077.

The phase detector in [Ochre](ochre.md) can answer only a binary question on each recorded single-coordinate experiment. Leave the sensor entirely. A different ceiling may invalidate a common interpretation of the [R3 benchmark](../../../../EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/README.md). Can even an oracle choose a hidden state giving the desired loss? Can a frozen program change the experiment to separate inability to express confidence from failure to learn?

## Physical interface

Use fresh CPU instances at the repository defaults d=32, heads=4, layers=2. In both models the last tanh constrains h to the unit box. Grant a counterfactual substitution of h, even on its boundary. Collect all V=248000 logits from each of 32 unit vectors. No other hidden data. This is equivalent to reconstructing the output weights. For any requested token y, Jensen gives CE ≥ log V − ||W_y − mean(W)||₁ over the whole original box. Require a bound above four for each tested target. Also check the original single-token benchmark seed 0 on all targets of dataset 17 separately, with no fitting on it.

Grant all arms the same optional scalar gain G = 6 / (sqrt(32) times the measured RMS of the basis replies). This is a supplied larger intervention space. Patch h in the unit box and scale logits by G. Implement as a temporary activation, leave weights intact and check hashes. Work in double arithmetic on exact float32 weights. Recheck selected commands directly at the head. This tests reachability for a **given** y. It cannot establish ability to predict y, whole-network attainability, transport-free credit assignment or autonomous creation of an actuator.

## One induction, then two transfers

Use only ComplexVocabLM seed 81200 for synthesis. Request the first eight distinct sorted IDs from the complete code vocabulary mapping of build_code_token_dataset(81200). Start from zero. At each of four steps, synthesize one common instruction minimizing mean best loss so far across these eight requests. Ties use first enumeration. No beam or seed selection. The next state is the actual attempted patch even if the incumbent remains earlier. Each instruction sees zero, the centered requested response column, its previous command, the probability-weighted mean centered column and the largest other logit's centered column. Initially both feedback columns are zero. Normalize registers by their RMS, leaving zero fixed. Take any ordered difference, normalize again by RMS or take its sign, multiply by 1/16, 1/8, 1/4, 1/2 or 1, then add to the previous command and clip to the unit box. Score by full responses. Offer no program template beyond those operations. Count evaluations including repeats. Freeze in .holo and independently rebuild from development evidence before transfer.

Use four seeds starting at each holdout's suffix. For R3 use ComplexVocabLM and all distinct test targets in build_code_token_dataset(seed). For V2 use CatalyticForwardAdapterV2 and every distinct result ID in positions 1 through 7 of test sequences from build_multitoken_dataset(seed). Only IDs matter, no frequency weights. Same command program, no optimization on either family. Score best of four attempted interventions per target and report hits below four separately. Retain all development and basis evidence when disconnecting feedback. Also remove gain at selected commands and shuffle commands across sorted IDs by one. Recompile selected commands analytically from the same basis and compare against native responses to 1e−8 in CE. Exact rebuild denies any necessity for persistent code or further physical access.

## Competitors and stop

Each fixed controller gets four attempts. Direct target RMS direction or sign with scales 1/8, 1/4, 1/2, 1 from zero. Also iterate target minus probability mean and target minus peak rival, starting with target alone. Normalize each difference by RMS or sign. Add and clip as above with each of the five constant rates, or halve the initial rate after each attempt. Award the best fixed controller in each family after scoring. Beyond this budget report a numerical convex reference via L-BFGS-B up to 80 iterations on the first and last requested ID per model. Report a tangent lower bound there. This solver sees the recovered matrix.

One acquisition, one byte replay. Record all failures. Stop at 900 CPU seconds per acquisition or replay. Require mean below four, advantage ≥0.05 nats, feedback deletion penalty ≥0.1, zero shuffled hits and all checks valid in each family. Keep access, synthesis, causal dependence and advantage separate. Neither family is independent evidence about natural language. A failed gate retires this controller.
