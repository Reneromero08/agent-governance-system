"""B8-fresh3: Sol's final gauge-aligned freshness probe.

Gauge fix: decoder c' = (c + i s)/sqrt2 rotates the rail by +pi/2.
  d = c_E - c                        (odd-residue frame coefficients)
  s_neutral = -i(sqrt2 - 1) c        (neutral rail: (c + i s_neutral)/sqrt2 == c)
  p = |c| (.) unit(-i d)             (phase-only packet, gauge-aligned: i p aligned with d)
  s = s_neutral + p
  c' = c + i p / sqrt2               (exact source contributes only the odd-residue PHASE)
  y' = y_perp + F c' = y_H + F(i p)/sqrt2

Built-in wiring check: p=0 (neutral) must reproduce nopacket EXACTLY.
Wiring identity: h'_oracle - h'_nopacket == Re(F(c_E - c_H)) - printed.

Variants: correct (unit(-i d)) | deranged (strict cyclic) | random |
neutral (= nopacket check) | exactframed (y_perp + F c_E).
PRIMARY metric: immediate output cos + relL2 (Re(y') vs exact real
output). Secondary: real exact suffix logits.

Decision per Sol: correct > deranged/random locally -> phase carries
local info (prior decoder was wrong gauge; transport still separately
falsified). correct == controls -> close the phase-only construction.
exactframed ineffective -> close this k=32 frame regardless.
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
TSTART, TEND = probe.WINDOW.start, probe.WINDOW.stop
real_forward = probe.real_forward


def main():
    freshness.compare(3)


if __name__ == "__main__":
    main()
