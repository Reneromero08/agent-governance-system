# AND-tree elapsed ticks and controls

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B fuse_audit.py
Research-Gate: diagnostic replay of trial 010

Each time is the median of six boot means, including per-job costs.
Ratios compare within boots before taking the median. Spread is
maximum absolute deviation. Below one favors the shared implementation.
The unrolled method uses an ordinary lookup loop for dependent chains.
The independent control toggles and restores the byte beside a direct AND.
Split uses separate addition and restoration at all levels.

## 64-independent-uniform

Fastest shared / fastest direct 1.7091 +/- 0.1961.
Full XADD / split 1.0748.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 2,078.79 | 32.481 | 1.2153 | 0 |
| lookup | 1,784.09 | 27.876 | 1.0702 | 3 |
| unrolled | 2,686.84 | 41.982 | 1.4779 | 3 |
| independent | 4,995.72 | 78.058 | 3.2849 | 0 |
| split | 6,971.90 | 108.936 | 4.2763 | 0 |
| full_xor | 7,728.66 | 120.760 | 5.0393 | 0 |
| table_xor | 3,096.73 | 48.386 | 1.8785 | 0 |
| full_add | 7,425.00 | 116.016 | 4.8470 | 0 |
| table_add | 2,711.41 | 42.366 | 1.7091 | 0 |

## 64-independent-dense

Fastest shared / fastest direct 1.7120 +/- 0.1018.
Full XADD / split 1.0707.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 1,349.05 | 21.079 | 1.1306 | 0 |
| lookup | 1,391.69 | 21.745 | 1.1611 | 0 |
| unrolled | 1,193.25 | 18.645 | 1.0000 | 6 |
| independent | 3,936.74 | 61.512 | 3.2888 | 0 |
| split | 5,532.37 | 86.443 | 4.6220 | 0 |
| full_xor | 6,268.03 | 97.938 | 5.2197 | 0 |
| table_xor | 2,399.51 | 37.492 | 2.0224 | 0 |
| full_add | 5,906.27 | 92.285 | 4.9640 | 0 |
| table_add | 2,030.52 | 31.727 | 1.7120 | 0 |

## 64-chain-uniform

Fastest shared / fastest direct 1.4493 +/- 0.0160.
Full XADD / split 1.0555.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 2,172.59 | 33.947 | 1.0832 | 3 |
| lookup | 2,294.72 | 35.855 | 1.1486 | 0 |
| unrolled | 2,038.04 | 31.844 | 1.0539 | 3 |
| independent | 4,943.69 | 77.245 | 2.5410 | 0 |
| split | 7,041.13 | 110.018 | 3.6069 | 0 |
| full_xor | 7,557.83 | 118.091 | 3.9794 | 0 |
| table_xor | 3,287.51 | 51.367 | 1.6856 | 0 |
| full_add | 7,308.80 | 114.200 | 3.8378 | 0 |
| table_add | 2,823.42 | 44.116 | 1.4493 | 0 |

## 64-chain-dense

Fastest shared / fastest direct 1.4490 +/- 0.0149.
Full XADD / split 1.0523.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 1,543.16 | 24.112 | 1.0000 | 6 |
| lookup | 1,867.63 | 29.182 | 1.2077 | 0 |
| unrolled | 1,714.86 | 26.795 | 1.1071 | 0 |
| independent | 3,972.44 | 62.069 | 2.5701 | 0 |
| split | 5,638.45 | 88.101 | 3.6333 | 0 |
| full_xor | 6,213.69 | 97.089 | 4.0315 | 0 |
| table_xor | 2,692.04 | 42.063 | 1.7436 | 0 |
| full_add | 5,878.66 | 91.854 | 3.8232 | 0 |
| table_add | 2,238.79 | 34.981 | 1.4490 | 0 |

## 4096-independent-uniform

Fastest shared / fastest direct 2.5920 +/- 0.1743.
Full XADD / split 1.0776.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 54,547.25 | 13.317 | 1.4776 | 0 |
| lookup | 46,884.78 | 11.446 | 1.2809 | 0 |
| unrolled | 37,321.44 | 9.112 | 1.0000 | 6 |
| independent | 217,613.19 | 53.128 | 5.8199 | 0 |
| split | 311,279.84 | 75.996 | 8.3927 | 0 |
| full_xor | 363,696.12 | 88.793 | 9.8703 | 0 |
| table_xor | 105,976.09 | 25.873 | 2.8687 | 0 |
| full_add | 336,022.44 | 82.037 | 9.0700 | 0 |
| table_add | 96,482.12 | 23.555 | 2.5920 | 0 |

## 4096-independent-dense

Fastest shared / fastest direct 2.6548 +/- 0.1782.
Full XADD / split 1.0814.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 54,520.66 | 13.311 | 1.4679 | 0 |
| lookup | 47,195.81 | 11.522 | 1.2741 | 0 |
| unrolled | 37,052.03 | 9.046 | 1.0000 | 6 |
| independent | 219,903.72 | 53.687 | 5.9207 | 0 |
| split | 313,011.91 | 76.419 | 8.4373 | 0 |
| full_xor | 365,867.56 | 89.323 | 9.8879 | 0 |
| table_xor | 104,558.53 | 25.527 | 2.8257 | 0 |
| full_add | 339,037.94 | 82.773 | 9.0946 | 0 |
| table_add | 97,623.34 | 23.834 | 2.6548 | 0 |

## 4096-chain-uniform

Fastest shared / fastest direct 1.6330 +/- 0.0775.
Full XADD / split 1.0694.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 67,123.78 | 16.388 | 1.0000 | 6 |
| lookup | 80,492.34 | 19.651 | 1.1919 | 0 |
| unrolled | 79,865.66 | 19.498 | 1.1834 | 0 |
| independent | 221,158.25 | 53.994 | 3.2850 | 0 |
| split | 314,576.31 | 76.801 | 4.7573 | 0 |
| full_xor | 363,260.22 | 88.687 | 5.4484 | 0 |
| table_xor | 123,494.44 | 30.150 | 1.8554 | 0 |
| full_add | 340,178.00 | 83.051 | 5.0436 | 0 |
| table_add | 107,976.41 | 26.361 | 1.6330 | 0 |

## 4096-chain-dense

Fastest shared / fastest direct 1.6339 +/- 0.0402.
Full XADD / split 1.0652.

| Method | Ticks per job | Ticks per tree | Relative to direct | Fastest boots |
|---|---:|---:|---:|---:|
| arithmetic | 66,979.25 | 16.352 | 1.0000 | 6 |
| lookup | 80,210.22 | 19.583 | 1.2029 | 0 |
| unrolled | 79,496.81 | 19.408 | 1.1924 | 0 |
| independent | 224,525.25 | 54.816 | 3.3261 | 0 |
| split | 317,592.97 | 77.537 | 4.7359 | 0 |
| full_xor | 363,544.66 | 88.756 | 5.4002 | 0 |
| table_xor | 124,377.81 | 30.366 | 1.8600 | 0 |
| full_add | 334,168.97 | 81.584 | 5.0232 | 0 |
| table_add | 108,477.06 | 26.484 | 1.6339 | 0 |
