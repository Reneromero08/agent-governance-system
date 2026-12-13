"""B8-fresh4: FIXED gauge-aligned freshness - proper random-phase null.

Differences from the historical b8_freshness3 run:
  1. RANDOM CONTROL: was angle(torch.randn) = +-1 signs (real) -> Re-
     collapse-degenerate (||Re(i F p)|| = 1.5e-8). FIXED: uniform
     complex phases ph = torch.rand * 2*pi -> p = |c| (.) exp(i ph).
     Sanity: print ||Re(i F p_random)|| - must be NONZERO.
  2. DERANGEMENT: prompt 0 self-matched (its deranged source prompt 3
     did not exist yet). FIXED: prepare the last prompt first,
     strict cyclic p <- (p-1) mod N.
  3. SUFFIX DROPPED: per Sol's terminal action, no more suffix tests on
     the broken dual->real bridge. Local output metrics are PRIMARY and
     the only valid instrument now.

Construction (gauge-aligned, per Sol): d = c_E - c;
s_neutral = -i(sqrt2-1)c; p = |c| (.) unit(-i d); s = s_neutral + p;
c' = c + i p/sqrt2; y' = y_perp + F c' (dual world), applied as
h' = h_real - yH_real + Re(y') on the real trajectory.

Variants: correct | deranged | random(proper) | neutral | exactframed(dual).

Metrics (PRIMARY): output cos + relL2 of Re(y') vs exact real output.
Decision per Sol: correct > deranged AND > random -> phase carries local
info (gauge-aligned); correct == controls -> close the phase-only
construction.
"""
if __package__:
    from . import _phase_probe as probe
    from . import b8_freshness as freshness
else:
    import sys
    from pathlib import Path

    _here = str(Path(__file__).resolve().parent)
    sys.path.insert(0, _here)
    try:
        import _phase_probe as probe
        import b8_freshness as freshness
    finally:
        sys.path.remove(_here)

EPS = probe.EPS
carrier = probe.carrier
build_frames = probe.build_frames
rms_norm_real = probe.rms_norm_real
dual_stage = probe.stage_forward
EXEC = list(probe.WINDOW)


def real_forward(eng, exact, ids):
    return probe.real_forward(eng, exact, ids, range(eng.num_layers))[:2]


def main():
    freshness.compare(4)


if __name__ == "__main__":
    main()
