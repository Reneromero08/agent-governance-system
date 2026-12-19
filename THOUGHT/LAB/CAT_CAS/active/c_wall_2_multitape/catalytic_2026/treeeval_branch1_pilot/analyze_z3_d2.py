#!/usr/bin/env python3
"""Analyze exact weight-3 Z_3^2 zero-set decoders over F_q for q in {7, 13, 19}.

MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: z6_multivariate_catalytic_decoder
BRANCH_STATUS: OPEN
"""
import itertools

def analyze_z3_d2(q, omega):
    # Find ALL weight <= 3 solutions to Q(v1,v2) = 0 on {(0,1),(1,0),(1,1)}, Q(0,0) = 1
    pts = [(0,1), (1,0), (1,1)]
    mons = [(a,b) for a in range(3) for b in range(3)]
    
    def solve_3x3(cols):
        # Solve 4x3 system: H_S * c = [0,0,0,1]^T mod q
        M = []
        for v1, v2 in pts:
            M.append([pow(omega, (a*v1 + b*v2) % 3, q) for a, b in cols] + [0])
        M.append([1]*len(cols) + [1])
        # Gaussian elimination
        nrows = 4
        ncols = len(cols)
        r = 0
        piv = []
        for c in range(ncols):
            p = next((i for i in range(r, nrows) if M[i][c] % q != 0), None)
            if p is None: continue
            M[r], M[p] = M[p], M[r]
            inv = pow(M[r][c], q - 2, q)
            M[r] = [(x * inv) % q for x in M[r]]
            for i in range(nrows):
                if i != r and M[i][c] % q != 0:
                    f = M[i][c]
                    M[i] = [(M[i][j] - f * M[r][j]) % q for j in range(ncols + 1)]
            piv.append(c)
            r += 1
        for i in range(r, nrows):
            if M[i][ncols] % q != 0:
                return None
        sol = [0] * ncols
        for i, c in enumerate(piv):
            sol[c] = M[i][ncols]
        if any(x == 0 for x in sol):
            return None
        return sol

    print(f"=== Z_3^2 over F_{q} (omega={omega}) ===")
    for w in [1, 2, 3]:
        sols = []
        for cols in itertools.combinations(mons, w):
            sol = solve_3x3(cols)
            if sol is not None:
                sols.append((cols, sol))
        print(f"  weight {w}: {len(sols)} solutions")
        for cols, sol in sols:
            # normalize so first coeff is 1
            inv0 = pow(sol[0], q - 2, q)
            norm = [(x * inv0) % q for x in sol]
            print(f"    support={cols}, norm_coeffs={norm}")

for q, om in [(7, 2), (13, 3), (19, 7)]:
    analyze_z3_d2(q, om)
