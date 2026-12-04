pragma circom 2.1.0;
template Circuit15() {
    signal input a;
    signal input b;
    signal output out;
    out <-- b != 0 ? a / b : 0;
    out * b === a;
}
