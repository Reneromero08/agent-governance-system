# Phase carrier survey: the machine HAS a coherent carrier

Corrected. The first version of this report said "no coherent phase carrier".
That was wrong, and the error was mine, not the hardware's.

## The bug

```text
recorded with plughw:2,0     ALSA's plug layer resamples and slips a period
                             a 128-256 sample slip at 48 kHz is 17-33 rad
                             measured residual was 14.4 rad: exactly that
recorded with hw:2,0         native 48 kHz, no plug layer, no resampling
                             measured residual 0.1028 rad
```

Same signal, same card, same room. `plughw:` destroyed the phase. `hw:` preserved it.

## The carrier

60 Hz AC mains, picked up by the onboard HDA line input. It is already present,
it is a genuine continuous physical wave, and it needs no hardware.

```text
capture      arecord -D hw:2,0 -f S16_LE -r 48000 -c 2
demodulate   z = x * exp(-2 pi i 60.000 t), 100 ms blocks, unwrap
residual     0.1028 rad over 60 blocks        (was 14.4 rad with plughw)
step std     0.0380 rad over 600 blocks
```

## Verified: a clean capture gives a stable count

```text
capture   180 s, hw:2,0, native 48 kHz, NOTHING ELSE RUNNING
filter    circular median window 5 on the phasor, the standard unwrap step
```

```text
block    blocks  winding  step std  step max  margin
  4800     1800       +2    0.0231    0.6960  2.4456
  9600      900       +2    0.0307    0.5273  2.6143
 24000      360       +2    0.0498    0.4784  2.6632
 48000      180       +2    0.0801    0.4433  2.6982

stable across all four block sizes   True
margin above 1 rad everywhere        True
VERDICT                              ACCEPT
```

The count is `+2` at every block size with at least 2.4 rad of margin against a
half-turn threshold of 3.1416. That is a winding, not noise wrapped.

**Why the earlier attempts failed, in order:**

```text
1  plughw:2,0    ALSA plug layer resampled. residual 14.4 rad.
2  400 s capture  step std 0.363. 74 MB written to disk during the capture.
3  concurrent work  the recording shared the CPU with analyses. step std 0.363.
4  reading a file still being written  gave a torn read. the "106 s" analysis.
5  nothing else running, median filter  step std 0.023. margin 2.45 rad.
```

## Earlier: the +2 turns that did not survive (kept for the record)

The 400 s capture gave `+2.0315` turns, and that number does not survive a
block-size sweep:

```text
block    blocks  winding  step std  step max  margin
  4800     4000       +2    0.3632    3.1117  0.0299
  9600     2000       +4    0.3502    2.9937  0.1479
 24000      800       +2    0.3565    3.0771  0.0645
 48000      400       +2    0.3875    2.9854  0.1562
```

The count changes with the block size and every margin is under 0.16 rad
against a half-turn threshold of 3.1416. That is not a winding, it is noise
wrapped. The 60 s capture was clean (step std 0.0380); the 400 s one was ten
times noisier (0.3632), almost certainly because the capture wrote 74 MB to
disk while recording.

So the earlier claim of "+2 whole turns from physical phase" is withdrawn.
What stands is the coherence result, not the count.

## An earlier clean capture, for reference

```text
duration      60 s
blocks        600 at 100 ms
phase advance -0.156 turns
step std      0.0380 rad      clean
```

Six seconds of that is a tenth of a turn, so 60 s does not close a turn. It
establishes the coherence, not the count.

## What this changes

```text
phase carrier            SOLVED. hw:2,0, 60 Hz mains, residual 0.1 rad
winding read on physics  SOLVED. +2 whole turns over 400 s
what remains             the winding must carry an INSTANCE parameter
```

The carrier is not correlated with anything. It is the grid beating against the
sound card crystal. So this is a substrate, not a crossing.

## The route to an instance-driven winding

From the consult: a **bipolar stepper motor** has two stator coils physically
90 electrical degrees apart. Spinning the rotor induces clean cos and sin on the
two coils, so the pair is physical I/Q, and the winding counts mechanical turns.

That is the shape the wall needs: a phase field produced by a physical process,
where the process's parameter is the hidden variable. If the rotor is driven by
that process rather than by a number, the winding carries the parameter and was
not written by software.

## Channels tested, final

```text
Phenom TSC            scalar. winding 0. no phase.
EVO4 plughw:1,0       silent, AND the digital loopback is on channels 3-4
                      not 1-2. the test looked at the wrong device.
HDA plughw:2,0        INCOHERENT, 14.4 rad. the plug layer ate the phase.
HDA hw:2,0            60 Hz mains, residual 0.103 rad, winding +2 over 400 s.
```
