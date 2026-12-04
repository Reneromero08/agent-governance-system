pragma circom 2.1.0;
template Circuit25() {
    signal input a;
    signal input b;
    signal ab[4];
    signal bb[4];
    signal d;
    signal db[5];
    signal output out;
    for (var i = 0; i < 4; i++) {
        ab[i] <-- (a >> i) & 1;
        ab[i] * (ab[i] - 1) === 0;
        bb[i] <-- (b >> i) & 1;
        bb[i] * (bb[i] - 1) === 0;
    }
    a === ab[0] + 2 * ab[1] + 4 * ab[2] + 8 * ab[3];
    b === bb[0] + 2 * bb[1] + 4 * bb[2] + 8 * bb[3];
    d <== a + 16 - b;
    for (var i = 0; i < 5; i++) {
        db[i] <-- (d >> i) & 1;
        db[i] * (db[i] - 1) === 0;
    }
    d === db[0] + 2 * db[1] + 4 * db[2] + 8 * db[3] + 16 * db[4];
    out <== 1 - db[4];
}
