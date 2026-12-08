pragma circom 2.1.0;
template Circuit05() {
    signal input x;
    signal output bits[254];
    var lc = 0;
    var e2 = 1;
    for (var i = 0; i < 254; i++) {
        bits[i] <-- (x >> i) & 1;
        bits[i] * (bits[i] - 1) === 0;
        lc += bits[i] * e2;
        e2 = e2 + e2;
    }
    lc === x;
}
