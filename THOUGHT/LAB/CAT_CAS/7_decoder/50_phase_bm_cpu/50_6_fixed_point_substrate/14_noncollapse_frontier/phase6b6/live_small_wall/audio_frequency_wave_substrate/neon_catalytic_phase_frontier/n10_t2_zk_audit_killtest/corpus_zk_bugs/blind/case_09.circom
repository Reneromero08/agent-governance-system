pragma circom 2.1.0;
template AuxCmp4() {
    signal input a;
    signal input b;
    signal output out;
    signal d;
    signal bits[5];
    d <== a + 16 - b;
    for (var i = 0; i < 5; i++) {
        bits[i] <-- (d >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
    }
    d === bits[0] + 2 * bits[1] + 4 * bits[2] + 8 * bits[3] + 16 * bits[4];
    out <== 1 - bits[4];
}

template Circuit09() {
    signal input a;
    signal input b;
    signal output q;
    signal output r;
    signal qb[4];
    signal rb[4];
    q <-- a \ b;
    r <-- a % b;
    a === q * b + r;
    for (var i = 0; i < 4; i++) {
        qb[i] <-- (q >> i) & 1;
        qb[i] * (qb[i] - 1) === 0;
        rb[i] <-- (r >> i) & 1;
        rb[i] * (rb[i] - 1) === 0;
    }
    q === qb[0] + 2 * qb[1] + 4 * qb[2] + 8 * qb[3];
    r === rb[0] + 2 * rb[1] + 4 * rb[2] + 8 * rb[3];
    component lt = AuxCmp4();
    lt.a <== r;
    lt.b <== b;
    lt.out === 1;
}
