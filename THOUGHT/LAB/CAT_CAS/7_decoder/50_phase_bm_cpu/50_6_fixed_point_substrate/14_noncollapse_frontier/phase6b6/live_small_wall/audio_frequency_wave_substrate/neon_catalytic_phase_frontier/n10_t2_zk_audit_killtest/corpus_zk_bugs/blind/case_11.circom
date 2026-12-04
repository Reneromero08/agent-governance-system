pragma circom 2.1.0;
template Circuit11() {
    signal input inL;
    signal input inR;
    signal input h_pub;
    signal input s;
    signal output outL;
    signal output outR;
    signal sq;
    s * (1 - s) === 0;
    outL <== (inR - inL) * s + inL;
    outR <== (inL - inR) * s + inR;
    sq <== outL * outL;
    h_pub === sq + outR;
}
