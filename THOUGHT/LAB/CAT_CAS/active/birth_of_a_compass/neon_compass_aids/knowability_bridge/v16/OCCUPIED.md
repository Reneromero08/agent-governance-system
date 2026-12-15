# Routing around reserved tape words

**[V16.0 guest results](RELEASE.md)** Both integrated million-stage QEMU runs matched independent numerical and physical routing traces. The study below records the separate experimental builds.

**Two availability maps can change the borrowed addresses without changing a reversible program's numerical answer.** A million-step native run switched between disjoint maps 499,598 times. It visited all 1,553 and 1,491 permitted positions in the respective maps. The same program restricted to just two positions per map produced the same complete numerical trace and a different physical trace.

This [R621 prototype](occupied_build.py) extends [R601](REVERSIBLE.md) in an isolated build. The caller provides two immutable 500-byte bitmaps. A set bit permits borrowing that word with its existing contents. Both maps must have at least two such positions. Neither can designate the eight bus words or the 88 reserved suffix words. The scheduler chooses between the maps using the low bit after each route state update. It does not infer availability from the stored value. A mask protects words from the arithmetic stage. Whole-tape verification still reads them.

## The address calculation

Let `m` be the number of permitted words in the active map and `s` the updated 32-bit route state. Define ranks `a = s mod m` and `b = (a + 1 + (s >> 16) mod (m − 1)) mod m`, with the remainder taken on the shifted state. The offset is between one and `m − 1`. The ordered list of set bits is injective on ranks, so the two addresses are distinct. With two all-ones maps the rule recovers the original R601 route. The counts need no assumption of uniformity.

The [selector](occupied.h) checks both actual positions against the active map and each other before the stage reads either cell. The math still uses the high four state bits to select a program. Each stage restores both borrowed values and checks the recovered result. Thus, under the same arithmetic and single-writer assumptions as R601, the rank choice cannot change the numerical sequence. The numerical SHA-256 covers the original state triples. A second SHA-256 consumes each ordered pair of physical indices as two little-endian 16-bit integers.

**Why check the route separately?** Swapping the two valid indices on the very last step preserved the entire numerical transcript and final tape. The host rejected the changed route digest. An out-of-range, forbidden or duplicate address at that step failed before publishing an answer. Twenty malformed cases per build exercised the outer policy, inner program and length checks. The verifier checks transcript consistency and trusts the pinned code to perform the reported loads and stores.

## Measured choices

The [first search](occupied_search.json) ranked four ways to translate the two ranks to addresses. The 16 held-out inputs used 16,384 stages each. Every variant included directory construction, validation, the arithmetic, inverse, readback and both SHA streams. The reference was the same loop with a linear scan per lookup.

| Method | Additional index bytes for both maps | Median relative speed | Wins |
| --- | ---: | ---: | ---: |
| Linear scan | 4 | 1.00× | Reference |
| Binary search over cumulative counts | 504 | 1.78× | 15/16 |
| Store every sixteenth position | 1,004 | 2.33× | 14/16 |
| Store every position | 16,004 | 3.34× | 15/16 |

The fixed sampling rule performed poorly on separated islands and lost to a scan with just two permitted addresses. The [second search](adaptive_routes.json) tested five new capacities and the four controls. The [adaptive index](rank_hint.h) assigns each map the smallest power-of-two sampling stride that fits its directory. Up to capacity it records all addresses. Larger maps can still require a linear scan across a long forbidden interval. The full table permits constant-time queries using space linear in the tape length. A prefix directory permits logarithmic search in the number of bitmap words. These bounds concern address selection alone.

The exploratory limit was 1,024 index bytes. The selection rule picked the smallest candidate within 95% of the fastest median relative speed under that limit on 18 tuning inputs. The winner holds 250 positions per map, 1,008 bytes including counts and shifts. There were 18 fresh test packets with 32,768 stages apiece.

| Reference | Adaptive median relative speed | Adaptive wins |
| --- | ---: | ---: |
| Linear scan | 2.700× | 16/18 |
| Binary search | 1.504× | 18/18 |
| Fixed sampling | 1.096× | 14/18 |
| Full table | 0.828× | 5/18 |

On a separate million-step run with 3,534 and 328 permitted cells, the adaptive directory took 85.35 ms. The full table took 69.43 ms. A run with an additional independent 128-shear observer inside every step took 329 ms. Independent Python verification of both traces took 1.132 s. The observer compared both borrowed preimages and both recovered results every step. The harness checked the entire tape, including exterior sentinels, after each run. Ranking tests covered all 400,657 valid ranks across 267 masks including repeated controls, plus 42 additional boundary cases for this capacity.

These times cover the native x86-64 loop and its call. Compilation, input generation, full host-tape copies and independent verification are outside that clock. The comparison is between R621 algorithms. It gives no revision 2 or QEMU speed ratio. The [32-bit compilation](occupied_preflight.json) reports 1,616 bytes for the selected main loop and 208 for its caller. The directory is inside that frame. Additional costs include callees, two 104-byte SHA contexts, 256 bytes of compiled maps, two saved words, an 80-byte result, a 1,004-byte input prefix, the original program and backup copies on the host. The guest still reserves its original stack.

## Replay

From the Lab root, the first command verifies the [earlier native frontier](NATIVE.md), replays the long numerical and physical traces and rechecks the timing selections. The remaining commands rerun the searches and 32-bit compiler preflight. All outputs go to standard output.

```bash
v=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v16
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_occupied.py" --verify
nice -n 15 ionice -c 3 "$py" -B -W error "$v/occupied_search.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/adaptive_routes.py"
nice -n 15 ionice -c 3 "$py" -B -W error "$v/check_occupied.py" --preflight
```

The [preflight](check_occupied.py) also checks the full native callback framing on nine successes and four refusals and rejects 428 altered or missing fields. The pending `--live` mode requires the [managed replay environment](README.md#reproduce-from-the-lab-root) and the pinned noninteractive launcher. It adds two long runs and checks both routers with a populated bus and both success and refusal. The optional images are isolated from NE15 and the delivery build.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: route reversibly under explicit per-stage permissions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite two-map family
CARRIER: catalytic_tape
GEOMETRY: two allowed words per step on 4000 occupied work cells
TAPE-NATIVE LOOP: check permission, compute, invert, verify and commit both digests
REPRO: repository Python -B -W error v16/check_occupied.py --verify
HARDWARE DEPENDENCY: QEMU/KVM only for the pending live gate
```
