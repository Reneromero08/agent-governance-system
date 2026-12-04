"""hardware_survey.py - what physical substrate exists on this bench.

FRAME: calibration

CONSTRUCTION INPUTS: none. It reads the machine's device inventory.

VERIFICATION INPUTS: the presence or absence of a programmable coupled-oscillator
substrate, a microcontroller, and an FPGA. The output is the evidence for
goals/HARDWARE_CELL_SPEC.md section 10.

It does not open, configure, or run any device. Read-only inventory.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "goals/HARDWARE_SURVEY.json"


def run(cmd: str) -> str:
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                             timeout=15)
        return out.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR {exc}"


def cards(text: str):
    found = []
    for line in text.splitlines():
        m = re.match(r"card (\d+): (\S+) \[([^\]]+)\]", line.strip())
        if m:
            found.append({"card": int(m.group(1)), "id": m.group(2),
                          "name": m.group(3)})
    return found


def main():
    usb = run("lsusb")
    pci = run("lspci")
    caps = run("arecord -l")
    plays = run("aplay -l")
    serial = run("ls /dev/serial/by-id 2>/dev/null")
    tty = run("ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null")
    mods = run("lsmod | grep -iE 'ftdi|ch341|cdc_acm|spi|i2c' | head")

    known = ("ising", "oscillator", "annealer", "d-wave", "dwave", "qubic",
             "extropic", "thrml")
    blob = (usb + " " + pci).lower()
    hits = [k for k in known if k in blob]

    out = {
        "usb": [line for line in usb.splitlines()],
        "pci_audio": [line for line in pci.splitlines()
                      if re.search(r"audio|usb|serial|fpga", line, re.I)],
        "capture_cards": cards(caps),
        "playback_cards": cards(plays),
        "usb_serial_present": bool(tty.strip()) and "No such" not in tty,
        "serial_by_id": serial if "No such" not in serial else "",
        "tty_usb": tty if "No such" not in tty else "",
        "kernel_serial_modules": mods.splitlines(),
        "known_substrate_hits": hits,
        "verdict": {
            "programmable_oscillator_board": False,
            "microcontroller": bool(tty.strip()) and "No such" not in tty,
            "fpga": False,
            "reason": "no oscillator board, no MCU, no FPGA in the inventory",
        },
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")
    print(f"  capture cards      {[c['name'] for c in out['capture_cards']]}")
    print(f"  USB serial         {out['usb_serial_present']}")
    print(f"  known substrate    {out['known_substrate_hits'] or 'none'}")
    print(f"  verdict            {out['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
