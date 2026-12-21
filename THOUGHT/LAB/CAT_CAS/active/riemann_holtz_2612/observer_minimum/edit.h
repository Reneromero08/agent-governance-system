/*
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify
*/
typedef unsigned U;
typedef unsigned char B;
typedef unsigned long long D;
typedef struct {B a[96],b[96],n,m;} Input;
U solve(U mode,const Input *p);
extern U costs[7];
