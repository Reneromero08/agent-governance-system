pragma circom 2.1.0;
template Circuit26() {
    signal input x;
    signal input k;
    signal t1;
    signal t2;
    signal output out;
    t1 <== x + k;
    t2 <== t1 * t1;
    out <-- t2 * t1 + k;
}
