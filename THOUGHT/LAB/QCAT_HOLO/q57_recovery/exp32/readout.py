"""Regenerate the human-readable evidence tables from the immutable worker log."""
from statistics import median, mean

from .trial import logs, report, arms, PANELS, read, PAIRS, require


def main():
    data, times = logs()
    gate = report(data, times)
    require(read(PAIRS) == gate, "gate rows differ")
    print("""# Every diary and every service

Research-Gate: diagnostic reading of the preregistered single draw.

[Report](README.md) · [Raw answers and costs](runs.jsonl) · [Gate pairs](pairs.json)
· [Generator](readout.py)

Bell is the normalized overlap after actually applying the QR receiver.
Upper is a numerical dual bound. Fixed uses the hidden marginal itself.
Polar uses one step. Wrong uses a receiver for a different code. Rejected is
the wrong receiver's discarded probability, included in its score. Δhidden
is the absolute change under a hidden-only rotation. A and B are independent
unknown message fidelities. Each row uses the same messages across arms.

| Bits emitted | Case | Bell | Upper − Bell | Fixed | Polar | Wrong | Rejected | Δhidden | A | B | Steps |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for n in PANELS:
        for i, (x, c) in enumerate(zip(data[n, "qr"], data[n, "control"], strict=True)):
            y = c["independent"]
            print(f"| {n} | {i} | {x['bell']:.10f} | {y['upper']-x['bell']:.2g} |"
                  f" {y['fixed']:.10f} | {y['polar']:.10f} | {c['wrong']['bell']:.8f} |"
                  f" {c['wrong']['rejection']:.8f} | {abs(c['sham']['bell']-x['bell']):.2g} |"
                  f" {x['messages'][0]:.10f} | {x['messages'][1]:.10f} | {x['steps']} |")
    print("""
## Costs by service

Eight codes, one Bell input and two additional messages per code in each
service. All times below in milliseconds. The first three columns include
fresh process launch, imports, checks and return. CPU includes driver and
worker process time sampled before exit. Phase columns are separate
medians of internal wall intervals and exclude startup. Source includes
generation and fingerprint. Apply includes secret generation, encoding,
loss, receiver and final discard. RSS is maximum worker MiB. Code and
program sizes count raw complex128 bytes per encoder, excluding Python
object overhead. I/O is total request and response bytes over the three
runs. A faster receiver with a fidelity loss beyond tolerance is ineligible.

| Bits | Receiver | Run 1 | Run 2 | Run 3 | CPU median | Source | Compile | Apply | Check | RSS | Code B | Program B | I/O B | Matched |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|""")
    for n in PANELS:
        g = gate["rows"][f"diary-emissions-{n}-x8"]
        for method in arms(n):
            bills, x = times[n, method], data[n, method][0]
            walls = " | ".join(f"{b['elapsed_ns']/1e6:.2f}" for b in bills)
            cpu = median(b["process_ns"]+b["driver_ns"] for b in bills)/1e6
            phases = " | ".join(f"{median(sum(t[key] for t in b['timings']) for b in bills)/1e6:.2f}"
                                for key in ("source","compile","operate","check"))
            matched = ("candidate" if method == "qr" else
                       "yes" if method in g["qualified"] else "no")
            print(f"| {n} | {method} | {walls} | {cpu:.2f} | {phases} |"
                  f" {max(b['peak_mib'] for b in bills):.2f} | {x['source_bytes']} |"
                  f" {x['program_bytes']} | {sum(b['request_bytes']+b['response_bytes'] for b in bills)}"
                  f" | {matched} |")
    print("""
## Decision by panel

Protected ratio divides the slowest candidate time by the fastest observed
time across matched rivals. The plan requires a ratio of 0.9 or less for
each panel. Check includes reference prediction and hidden control errors.

| Bits | Mean Bell | ≥0.99 | Best rival | Median QR / rival | Protected ratio | Wrong-code drop | Max check |
|---:|---:|---:|---|---:|---:|---:|---:|""")
    for n in PANELS:
        g = gate["rows"][f"diary-emissions-{n}-x8"]
        bells = [x["bell"] for x in data[n,"qr"]]
        r = g["candidate"]["value"]
        print(f"| {n} | {mean(bells):.10f} | {sum(x >= .99 for x in bells)}/8 |"
              f" {g['baseline_method']} | {r:.4f} | {r+g['uncertainty']:.4f} |"
              f" {g['signal']:.6f} | {max(c['max check error'] for c in g['all_costs'].values()):.2g} |")
    print("""
## Accounting outside the race

All controls include wrong-code compilation, application, the hidden
rotation and an independent verifier. The two short panels also rerun
literal and streamed channels with both correct and mismatched programs.
Totals are sequential calls. They exclude Git, documentation, replay and
the outer driver's receipt management between calls.

| Worker group | Calls | Wall s | CPU s | Peak MiB | Request + reply bytes |
|---|---:|---:|---:|---:|---:|""")
    all_bills = []
    for label, group in ([("Diary", times[0, "diary"])] +
                         [(f"Controls {n}", times[n, "control"]) for n in PANELS] +
                         [("All timed services", [b for n in PANELS for k in arms(n)
                                                 for b in times[n, k]])] + [("Total", None)]):
        if group is None:
            group = all_bills
        else:
            all_bills.extend(group)
        print(f"| {label} | {len(group)} | {sum(b['elapsed_ns'] for b in group)/1e9:.3f} |"
              f" {sum(b['process_ns']+b['driver_ns'] for b in group)/1e9:.3f} |"
              f" {max(b['peak_mib'] for b in group):.2f} |"
              f" {sum(b['request_bytes']+b['response_bytes'] for b in group)} |")


if __name__ == "__main__":
    main()
