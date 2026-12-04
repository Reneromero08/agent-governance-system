# QEMU + EVO4: the readout chain on real devices

- **Date:** 2026-12-01
- **Status:** RUN. Validates the analog readout, **not** the physical carrier.
- **Guest:** a private QEMU build, not the Phenom and not the existing Windows VMs.
- **Evidence:** `experiments/E40_qemu_evo.py`, `E40_qemu_evo.json`, 17/17 checks.

---

## 1. What was built

The installed `/boot/vmlinuz-7.0.0-44-generic` is mode `600 root`, so QEMU cannot open
it. The same version was downloaded as a `.deb` (`7.0.0-44.44`), extracted with
`dpkg-deb`, and the extracted kernel is readable. On top of it:

```text
kernel      the host version, from its .deb
initramfs   busybox (static) + a static C generator + init
image       64 MB ext4 on virtio-blk; VIRTIO_BLK=y and EXT4_FS=y in the kernel
boot        qemu-system-x86_64 -enable-kvm -cpu host -kernel ... -initrd ...
            -append "console=ttyS0 rdinit=/init panic=-1" -drive share.img
```

The guest mounts `/dev/vda`, runs `oscgen` for four cells, writes the WAVs, and powers
off. The host dumps them with `debugfs`.

`oscgen.c` integrates the Kuramoto dynamics on the public ring graph at 48 kHz, with
the slow phase modulating a 1 kHz carrier. The audio is 4 channels, 32-bit. This is
class (a): the dynamics is computed by the guest CPU.

## 2. The two cells of the chain

```text
digital   the guest's WAV, analysed directly
analog    the WAV played to hw:1,0 (EVO4), captured on hw:2,0 (HDA line-in)
```

The EVO4 is the DAC. The HDA is the ADC. The EVO4's own input is not coupled to its
output: a 1 kHz tone reads `12.5x` the band median and the winding is rejected
(`|A-C| = 1.67`). The HDA line-in reads the same tone at `923-1347x`, clean, and the
winding is accepted. The hardware spec's "EVO4 as ADC" is corrected accordingly.

## 3. The result

Rates in turns per second, two estimators per cell.

```text
cell     digital   analog    delta      A      C   |A-C|   1 kHz
fm       +0.0821   +0.0805   -0.0016   +0.78    1   0.219    923
null     +0.1891   +0.1816   -0.0074   +1.80    2   0.202   1057
defect   -0.0212   -0.0283   -0.0070   -0.28    0   0.280   1292
random   -0.0207   -0.0277   -0.0070   -0.27    0   0.274   1347
```

The analog rate matches the digital to `0.0074` turns/s or better. The instance
ordering survives: `null > fm > defect ~ random` on both. The analog estimators agree on
4/4. The EVO4/HDA path preserves the slow phase.

The first analysis read the analog total short because `arecord` starts about `1.7` s
after `aplay`; the window included silence. The fix is the signal-present window (block
magnitude above 15 per cent of the maximum), which is now part of `E40`. The estimator
logic itself was also corrected: the crossing count was detecting zero crossings of
`cos(psi)` (the imaginary axis) instead of `sin(psi)` with `cos(psi) > 0` (the positive
real axis).

## 4. What it establishes

```text
the analog chain preserves the slow Kuramoto phase to < 0.008 turns/s
the instance ordering survives the DAC/ADC path
the two-estimator read works on a real captured signal, 4/4
the readout is ready to be attached to a physical oscillator board
```

## 5. What it does not establish

```text
the hardware cell. the dynamics is computed by the guest CPU (class a).
the physical carrier. there is still no oscillator network on the bench.
any claim about d. the winding is a function of the public graph.
```

The hardware cell remains `goals/HARDWARE_CELL_SPEC.md`: a physical oscillator board
whose energy is the public graph. What E40 adds is that the readout end of that cell is
already validated on the real devices, so when the board exists the only new element is
the board itself.

## 6. Reproduce

```bash
cd THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit/experiments
bash qemu_evo_build.sh /tmp/opencode/qemu_join
```

The script downloads the kernel `.deb`, builds the initramfs and image, boots QEMU,
dumps the WAVs, plays them to the EVO4, captures the HDA, and runs the analysis. It
needs `qemu-system-x86_64`, `busybox`, `gcc`, `mke2fs`, `debugfs`, `cpio`, and access to
`/dev/kvm` and the two sound cards.
