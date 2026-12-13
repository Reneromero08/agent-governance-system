"""B8-fresh2: Sol's decisive rerun - oracle-verified freshness triangle.

WORLD = REAL boundary (consistent per Sol): reference = full exact REAL
trajectory logits; local states = real holo trajectory; suffix = real
exact continuation (sanity check: suffix from exact real state at t must
reproduce the reference to tolerance). The COMPLEX dual world (carrier
rails) is used ONLY to measure the odd-residue phase channel and build
the packet; the correction is collapsed to Re at the point of injection.

Correction per stage t (Sol's algebra):
  c     = F^+ yH          (dual-world holo coefficients)
  y_perp = yH - F c       (orthogonal complement preserved)
  s     = |c| (.) unit(F^+ b)  (holo magnitudes)
  c'    = (c + i s)/sqrt2 (SU(2))
  y'    = y_perp + F c'
  h'    = h_real - yH_real + Re(y')

ORACLE control (mechanical identity): s_oracle = -i(sqrt2 c_E - c) makes
c' == c_E exactly; y' == y_perp + F c_E == the exact framed output. If the
identity error is not ~0 the decoder algebra is broken. (Thus oracle and
exactframed are the SAME control - printed once.)

Variants: fresh (that stage's exact residue) / stale (L3 transported) /
deranged (strict cyclic: prompt p <- prompt (p-1) mod N) / random /
nopacket / oracle(=exactframed).

Metrics per stage per variant: local hidden cos (Re(h'), exact real
state), output cos (Re(y'), exact real output), exact-REAL-suffix
boundary logit cos. Residual energy in/out of F printed.

Interpretation (Sol): oracle identity fails -> broken; oracle ok and
fresh > deranged/random -> local phase info exists; oracle ok, fresh
fails but oracle/exactframed works -> phase without amplitude is
insufficient; fresh == deranged == random locally under valid reference
-> close the phase-only construction; fresh works locally but stale
does not -> extraction works, transport fails.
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
polar = probe.polar
L0 = 3
T0 = probe.EXTRACTION
TSTART, TEND = probe.WINDOW.start, probe.WINDOW.stop
real_forward = probe.real_forward


def main():
    freshness.compare(2)


if __name__ == "__main__":
    main()
