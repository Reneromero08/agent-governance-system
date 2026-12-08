pragma circom 2.1.0;
template Circuit22() {
    signal input val;
    signal output lo;
    signal output hi;
    lo <-- val % 256;
    hi <-- val \ 256;
    val === lo + 256 * hi;
}
