#!/bin/bash
# qemu_evo_build.sh - reproduce E40: a private QEMU guest, the EVO4 as DAC, the HDA as ADC.
#
# This is NOT the Phenom and NOT the existing Windows VMs. It uses the host kernel
# (extracted from its .deb because /boot/vmlinuz is mode 600), a private initramfs with
# busybox, and a 64 MB virtio ext4 image. The guest writes four WAVs; the host plays
# them to the EVO4 and captures the HDA line-in.
#
# Usage: bash qemu_evo_build.sh [/tmp/opencode/qemu_join]
set -euo pipefail

WORK=${1:-/tmp/opencode/qemu_join}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK/root/bin" "$WORK/share"
cd "$WORK"

# 1. a readable kernel of the running version
if [ ! -d extracted ]; then
  apt-get download "linux-image-$(uname -r)"
  dpkg-deb -x linux-image-*.deb extracted
fi
KERNEL=$(ls extracted/boot/vmlinuz-* | head -1)

# 2. the guest program
gcc -O2 -static -o root/oscgen "$HERE/oscgen.c" -lm

# 3. busybox and init
cp /usr/bin/busybox root/bin/busybox
cat > root/init <<'SH'
#!/bin/busybox sh
/bin/busybox --install -s
mount -t proc proc /proc
mount -t sysfs sys /sys
mount -t devtmpfs dev /dev
mkdir -p /mnt
mount -t ext4 /dev/vda /mnt
/oscgen fm 0.6 10 /mnt/osc_fm.wav
/oscgen null 0.6 10 /mnt/osc_null.wav
/oscgen defect 0.6 10 /mnt/osc_defect.wav
/oscgen random 0.6 10 /mnt/osc_random.wav
sync
umount /mnt
/bin/busybox poweroff -f
SH
chmod +x root/init root/oscgen root/bin/busybox

# 4. initramfs and ext4 image
(cd root && find . | cpio -o -H newc 2>/dev/null | gzip -1 > ../initramfs.cpio.gz)
dd if=/dev/zero of=share.img bs=1M count=64 status=none
mke2fs -t ext4 -F -q share.img

# 5. boot, generate, power off
qemu-system-x86_64 -enable-kvm -cpu host -kernel "$KERNEL" -initrd initramfs.cpio.gz \
  -append "console=ttyS0 rdinit=/init panic=-1" -nographic -m 256 \
  -drive file=share.img,format=raw,if=virtio

# 6. dump the guest's WAVs
for f in osc_fm.wav osc_null.wav osc_defect.wav osc_random.wav; do
  debugfs -R "dump /$f ./$f" share.img 2>/dev/null || true
done

# 7. play each to the EVO4 and capture the HDA line-in
#    the EVO4 playback is set to 128/254 to keep the HDA out of clipping
amixer -c 1 cset numid=4 128,128,0,0 >/dev/null 2>&1 || true
for m in fm null defect random; do
  aplay -D hw:1,0 "osc_$m.wav" >/dev/null 2>&1 &
  AP=$!
  sleep 0.15
  arecord -D hw:2,0 -f S16_LE -r 48000 -c 2 -d 10 "cap_$m.wav" >/dev/null 2>&1
  wait $AP 2>/dev/null || true
done

# 8. analyse
python3 "$HERE/E40_qemu_evo.py" --dir "$WORK"
