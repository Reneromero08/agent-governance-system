pragma circom 2.1.0;
template Circuit02() {
    signal input pk;
    signal input domain;
    signal input sk;
    signal output nullifier;
    pk === sk * sk;
    nullifier <== sk + domain;
}
