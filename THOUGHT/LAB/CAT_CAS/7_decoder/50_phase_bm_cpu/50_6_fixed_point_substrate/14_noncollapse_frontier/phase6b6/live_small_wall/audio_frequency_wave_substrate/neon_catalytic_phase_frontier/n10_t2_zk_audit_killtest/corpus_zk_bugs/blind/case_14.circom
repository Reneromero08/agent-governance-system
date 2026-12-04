pragma circom 2.1.0;
template Circuit14() {
    signal input x;
    signal inv;
    signal output out;
    inv <-- x != 0 ? 1 / x : 0;
    out <== -x * inv + 1;
    x * out === 0;
}
