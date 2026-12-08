pragma circom 2.1.0;
template Circuit03() {
    signal input secret;
    signal input recipient;
    signal output commitment;
    signal sq;
    sq <== secret * secret;
    commitment <== sq + secret;
}
