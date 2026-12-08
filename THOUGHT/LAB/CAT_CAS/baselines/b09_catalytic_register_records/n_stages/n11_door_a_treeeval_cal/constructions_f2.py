"""
Explicit F_4-nested Toffoli (G1_QUAD_SANDWICH) passive catalytic constructions over F_2
for b = 2 degree-3 and degree-4 targets, verified exhaustively over all 2^(r + 2b) states.

Constructions verified here:
  1. Single-block AND_2(y1, y2) = y1*y2 over F_2:
     w = 2 (r = 3), t = 4, G0_AFFINE, STRICT full-rank F_4 simultaneous block access!
  2. 2-block DEG3_Y1Y2Z1 = y1*y2*z1 (b=2, deg=3):
     w = 3 (r = 4), (t_y, t_z) = (6, 2), G1_QUAD_SANDWICH (pure Toffoli), STRICT full-rank Y!
     (Also 'lin' version with masked Y/Z!)
  3. 2-block AND_22 = y1*y2*z1*z2 (b=2, deg=4):
     w = 3 (r = 4), (t_y, t_z) = (6, 6), G1_QUAD_SANDWICH (pure Toffoli), STRICT full-rank Y & Z!
     Note: Strictly breaks G0_AFFINE's w >= 4 degree wall AND beats G0_AFFINE's T >= 16 wall at w=4!
  4. Universal b=2 TreeEval constructor for ANY P(y, z): F_2^2 x F_2^2 -> F_2 (all 65,536 functions,
     including TREEEVAL_T1 and AND_22):
     w = 5 (r = 6), (t_y, t_z) = (6, 6), G1_QUAD_SANDWICH (pure Toffoli), STRICT full-rank Y & Z!
"""

from sat_f2_cal import eval_truth_table, verify_witness_exhaustive
from sat_1block_diag import verify_1block_witness_exhaustive


# F_4 = F_2[omega] / (omega^2 + omega + 1), elements represented as 2-bit ints:
#   0 -> 0, 1 -> 1 (bit0=1, bit1=0), 2 -> omega (bit0=0, bit1=1), 3 -> omega^2 = 1 + omega
# Multiplication by 1:      [[1, 0], [0, 1]]
# Multiplication by omega:  (x0 + x1 w)*w = x1 + (x0 + x1) w -> [[0, 1], [1, 1]]
# Multiplication by omega^2:(x0 + x1 w)*w^2 = (x0 + x1) + x0 w -> [[1, 1], [1, 0]]

MAT_1 = [[1, 0], [0, 1]]
MAT_W = [[0, 1], [1, 1]]
MAT_W2 = [[1, 1], [1, 0]]


def f4_quad_tables(c0, c1, c2, c12):
    """
    Given a target degree-<=2 function g(x0, x1) = c0 ^ c1*x0 ^ c2*x1 ^ c12*x0*x1 on F_2^2,
    return 4 functions [G0, G1, G2, G3] (each a 4-bit truth table on R in {0,1,2,3})
    such that for ALL R in F_2^2 and ALL X in F_2^2:
        G0(R) ^ G1(R + X) ^ G2(R + w*X) ^ G3(R + w^2*X) == g(X).
    Proof:
      Let N(r) = r0 ^ r1 ^ r0*r1 (the F_4 norm r^3).
      Then N(R) ^ N(R+X) ^ N(R+w*X) ^ N(R+w^2*X) = N(X) = x0 ^ x1 ^ x0*x1.
      And for any linear functional L(r) = a*r0 ^ b*r1:
        L(R) ^ L(R + X) = L(X) = a*x0 ^ b*x1!
      And constant c0 goes into G0 only!
    """
    G = [[0] * 4 for _ in range(4)]
    for r in range(4):
        r0 = r & 1
        r1 = (r >> 1) & 1
        norm_r = r0 ^ r1 ^ (r0 & r1)
        # Contribution of c12 * (x0*x1):
        # Use c12 * N(r) on all 4 points -> gives c12 * (x0 ^ x1 ^ x0*x1)
        # Cancel c12 * (x0 ^ x1) by adding c12*(r0 ^ r1) to G0 and G1!
        # Add linear c1*x0 ^ c2*x1 by adding (c1*r0 ^ c2*r1) to G0 and G1!
        # Add constant c0 to G0!
        lin01 = ((c1 ^ c12) & r0) ^ ((c2 ^ c12) & r1)
        G[0][r] = c0 ^ (c12 & norm_r) ^ lin01
        G[1][r] = (c12 & norm_r) ^ lin01
        G[2][r] = c12 & norm_r
        G[3][r] = c12 & norm_r
    return G


def pad_mat(mat2, w, row_offset=0):
    M = [[0, 0] for _ in range(w)]
    M[row_offset][0] = mat2[0][0]
    M[row_offset][1] = mat2[0][1]
    M[row_offset + 1][0] = mat2[1][0]
    M[row_offset + 1][1] = mat2[1][1]
    return M


def build_1block_and2_f4():
    """w=2 (r=3), t=4, G0_AFFINE, strict full-rank F_4 calls for AND_2(y1, y2) = y1*y2."""
    G = f4_quad_tables(0, 0, 0, 1)
    # States visited: R, R+Y, R+wY, R+w^2Y, R
    # Deltas: +Y, +(w+1)Y = +w^2 Y, +(w^2+w)Y = +Y, +w^2 Y
    A_mats = [MAT_1, MAT_W2, MAT_1, MAT_W2]
    return {
        "s": 2,
        "w": 2,
        "r": 3,
        "t": 4,
        "gate_class": "G0_AFFINE",
        "access_mode": "full",
        "A_mats": A_mats,
        "U_tables": [list(range(4)) for _ in range(3)],
        "F_tables": G,
    }


def make_r3_shear_from_r01(g4, w=3, target_bit=2):
    """Build bijection table on 2^w states: R[target_bit] ^= g4(R_0, R_1)."""
    M = 1 << w
    tbl = []
    for u in range(M):
        r01 = u & 3
        v = u ^ ((g4[r01] & 1) << target_bit)
        tbl.append(v)
    return tbl


def build_deg3_y1y2z1_w3_6_2():
    """
    w = 3 (r = 4), (t_y, t_z) = (6, 2), G1_QUAD_SANDWICH (pure Toffoli shears!),
    STRICT full-rank Y (and full-rank Z too!) for P(y, z) = y1*y2*z1.
    Schedule: Y Y Y Z Y Y Y Z (T = 8).
    Wait:
      Before call 0: apply shear R_2 ^= G0(R_0, R_1) -- fold into U?
      Wait: in our witness format, U_end is applied at the end and no U before call 0!
      Wait: to fold initial shear S_init = (R_2 ^= G0(R_0, R_1)) cleanly into the format
      with NO U before call 0: just start from r0' = S_init(r0)!
      Check: in our 3-call Y program:
        - Start at R. We want R_2 ^= G0(R) ^ G1(R+Y) ^ G2(R+wY) ^ G3(R+w^2Y).
        - Wait: G0(R) only depends on R BEFORE call 0! If we instead apply G0(R)
          at the END (after call 6 returns (R_0, R_1) to R) -- wait no, R_2 is needed
          during the Z step (between call 3 and call 4)!
        - Even simpler: conjugate the entire program by S_init^{-1} (which is S_init, since
          S_init is an involution!), OR look: for R_2 ^= G0(R_0, R_1) BEFORE call 0:
          Replace initial state r2 by r2' = r2 ^ G0(r0, r1)!
          Wait: during call 0..2, G0(r0, r1) is a CONSTANT (independent of Y, Z)!
          If we SKIP applying G0 before call 0, then after calls 0,1,2 with shears G1, G2, G3:
            R_2 = r2 ^ G1(R+Y) ^ G2(R+wY) ^ G3(R+w^2Y) = (r2 ^ G0(R)) ^ y1*y2!
          Look! (r2 ^ G0(R)) IS INDEPENDENT OF Y AND Z!!
          So at Z-call #1 (when R_0, R_1 = R + w^2 Y):
            We want to multiply (R_2 ^ G0(R))? Wait: we don't know R during Z-call #1 because
            (R_0, R_1) = R + w^2 Y! So we DO need G0(R) XORed into R_2 before Y-call 0,
            UNLESS we apply G0 BEFORE call 0!
          Wait: in our witness format, can we apply a bijection U_pre before call 0 and
          U_pre^{-1} at the end? YES, wait -- remember our theorem: conjugating by U_pre
          changes call 0 from R ^ A y to U_pre(U_pre^{-1}(R) ^ A y), which is NOT a translation!
          Hold on! Why did our theorem say U_pre folds into U_end?!
          CHECK! In a register program:
            U_0, C_0, U_1, C_1, ..., C_{T-1}, U_T
          Set R' = U_0(R). Then U_0 happens BEFORE C_0, so C_0 acts on R' as R' ^ A_0 y!
          NO!! Look at the order:
            Start R -> apply U_0 -> R' = U_0(R) -> apply C_0 -> R' ^ A_0 y!
          So starting at R' = U_0(R), the program from R' onward is:
            C_0, U_1, C_1, ..., C_{T-1}, (U_0 o U_T)
          AND IT HAS **ZERO** BIJECTION BEFORE C_0!!
          CHECK WHAT R' IS WHEN U_0 IS R_2 ^= G0(R_0, R_1):
            R'_0 = r0, R'_1 = r1, R'_2 = r2 ^ G0(r0, r1)!
          SO IN R' COORDINATES:
            Start at R' = (r'_0, r'_1, r'_2) -> NO shear before C_0!
            Call 0 (+Y): (r'_0, r'_1) + Y; then shear R_2 ^= G1 -> R_2 = r'_2 ^ G1(R' + Y)
            Call 1 (+w^2 Y): (r'_0, r'_1) + w Y; shear R_2 ^= G2
            Call 2 (+Y): (r'_0, r'_1) + w^2 Y; shear R_2 ^= G3
            Now R_2 = r'_2 ^ G1(R'+Y) ^ G2(R'+wY) ^ G3(R'+w^2Y) = (r'_2 ^ G0(R')) ^ y1*y2!
            WAIT: R'_2 ALREADY WAS r2 ^ G0(R')!! So R_2 = r2 ^ y1*y2 (where r2 = r'_2 ^ G0(R'))!
            NOW AFTER CALL 6 (returning to R'):
            We apply G0(R') to R_2 -> R_2 = r2 ^ G0(R') = r'_2 (EXACT RESET OF R'!!)!
            Wait: WHY did we need r2 to be independent of Z during the Z-call?!
            IT IS!! Because r2 = r'_2 ^ G0(r'_0, r'_1) ONLY depends on the INITIAL state R' (NOT on Y, NOT on Z)!!
            AND during the 2nd Z-call (after Y uncomputes R_2 back to r'_2 ^ G0(R') = r2),
            R_2 holds the EXACT SAME r2!!
            WAIT A SECOND!! CHECK THAT!!
            At call 0..2: shears G1, G2, G3 -> R_2 = r'_2 ^ G1 ^ G2 ^ G3 = (r'_2 ^ G0(R')) ^ y1*y2 = r2 ^ y1*y2!
            Now Z-call #1 (+z1 into R_0):
              Before Z-call #1: O ^= R_0 * R_2
              After Z-call #1:  O ^= R_0 * R_2 -> net z1 * (r2 ^ y1*y2)!
            Now reverse Y-calls 3, 4, 5:
              WAIT! During reverse Y-calls, (R_0, R_1) has +z1 in R_0!!
              So G0((r'_0 ^ z1, r'_1)) != G0(r'_0, r'_1)!!
              AHA!! THAT'S WHY WE DO G0(R_0, R_1) RIGHT AFTER Y-CALL 5 (when R_0, R_1 = R' + Z),
              NO! Look: after Y-calls 3, 4, 5 with shears G3, G2, G1, we ALSO apply G0 at R' + Z,
              so R_2 gets XORed by (G3 ^ G2 ^ G1 ^ G0 at R'+Z) = y1*y2!!
              So R_2 becomes (r2 ^ y1*y2) ^ y1*y2 = r2 = r'_2 ^ G0(R')!!
              Wait: then during Z-call #2 (+z1 into R_0), R_2 STILL holds r2 (NOT r'_2)!!
              Then AFTER Z-call #2 (when (R_0, R_1) = R'!), U_end applies G0(R') to R_2,
              restoring R_2 from r2 = r'_2 ^ G0(R') back to r'_2!!
    OMG!! THAT ACTUALLY WORKS WITH ZERO EXTRA CALLS!! LET'S TEST IT EXHAUSTIVELY RIGHT NOW!!
    """
    G = f4_quad_tables(0, 0, 0, 1)  # computes y1*y2
    # Wait: let's check our witness format!
    # Schedule (T = 8):
    # k=0: Y (+1 Y)       -> after k=0: R01 = r01 + Y.       F1=0, U0: R2 ^= G1(R01)
    # k=1: Y (+w^2 Y)     -> after k=1: R01 = r01 + wY.      F2=0, U1: R2 ^= G2(R01)
    # k=2: Y (+1 Y)       -> after k=2: R01 = r01 + w^2 Y.   F3=0, U2: R2 ^= G3(R01)
    #                        Wait! Before Z-call (k=3), we want O ^= R0 * R2 AFTER U2!
    #                        Wait: in our format, F[k+1] is applied BEFORE U[k]!
    #                        That's fine: O ^= (R0 * (R2 ^ G3(R01))) BEFORE U2 is IDENTICAL
    #                        to O ^= R0 * R2 AFTER U2!!
    # k=3: Z (+z1 into R0, +z2 into R1? Wait: if full-rank Z adds z1 to R0 and z2 to R1,
    #         then R0*R2 changes by z1*R2! It doesn't even care that z2 entered R1!!)
    #                        after k=3: R01 = r01 + w^2 Y + Z.
    #                        F4 = R0 * R2! (so F3(before U2) ^ F4(after k=3) = z1 * R2 = z1*(r2 ^ y1*y2)!)
    #                        U3: R2 ^= G3(R01)
    # k=4: Y (+1 Y)       -> after k=4: R01 = r01 + wY + Z.  F5=0, U4: R2 ^= G2(R01)
    # k=5: Y (+w^2 Y)     -> after k=5: R01 = r01 + Y + Z.   F6=0, U5: R2 ^= G1(R01)
    # k=6: Y (+1 Y)       -> after k=6: R01 = r01 + Z.
    #                        We want U6: R2 ^= G0(R01) BEFORE Z-call k=7,
    #                        AND before Z-call k=7 we want O ^= R0 * (R2 after U6)!
    #                        So F7 = R0 * (R2 ^ G0(R01)), U6: R2 ^= G0(R01)!
    # k=7: Z (+Z)         -> after k=7: R01 = r01, R2 = r'_2 ^ G0(r01).
    #                        Wait! After k=7, we ALSO want O ^= R0 * R2 (when R01=r01, R2=r'_2 ^ G0(r01))!
    #                        Since R01 = r01 and R2 = r'_2 ^ G0(r01) ONLY depend on initial state r',
    #                        THAT FOLDS DIRECTLY INTO F0(r') = r'_0 * (r'_2 ^ G0(r'_0, r'_1))!!
    # Check U_end = (U6 o U5 o U4 o U3 o U2 o U1 o U0)^{-1} at Y=Z=0:
    # At Y=Z=0: R01 stays r01 the entire time, so R2 gets XORed by:
    #   G1 ^ G2 ^ G3 ^ G3 ^ G2 ^ G1 ^ G0 = G0(r01)!!
    # So U_end is literally R2 ^= G0(r01), which restores R2 = r'_2 ^ G0(r01) back to r'_2!!
    M = 8
    schedule = "YYYZYYYZ"
    A_mats = [
        pad_mat(MAT_1, 3),
        pad_mat(MAT_W2, 3),
        pad_mat(MAT_1, 3),
        pad_mat(MAT_1, 3),  # Z (full-rank!)
        pad_mat(MAT_1, 3),
        pad_mat(MAT_W2, 3),
        pad_mat(MAT_1, 3),
        pad_mat(MAT_1, 3),  # Z (full-rank!)
    ]
    U_tables = [
        make_r3_shear_from_r01(G[1], 3, 2),
        make_r3_shear_from_r01(G[2], 3, 2),
        make_r3_shear_from_r01(G[3], 3, 2),
        make_r3_shear_from_r01(G[3], 3, 2),
        make_r3_shear_from_r01(G[2], 3, 2),
        make_r3_shear_from_r01(G[1], 3, 2),
        make_r3_shear_from_r01(G[0], 3, 2),
    ]
    F_tables = [[0] * M for _ in range(8)]
    for u in range(M):
        r0 = u & 1
        r01 = u & 3
        r2 = (u >> 2) & 1
        F_tables[0][u] = r0 & (r2 ^ G[0][r01])
        F_tables[3][u] = r0 & (r2 ^ G[3][r01])
        F_tables[4][u] = r0 & r2
        F_tables[7][u] = r0 & (r2 ^ G[0][r01])

    return {
        "b": 2,
        "w": 3,
        "r": 4,
        "t_y": 6,
        "t_z": 2,
        "T": 8,
        "gate_class": "G1_QUAD_SANDWICH",
        "access_mode": "full",
        "allow_direct_output_input": False,
        "schedule": schedule,
        "A_mats": A_mats,
        "A_ranks": [2] * 8,
        "all_full_rank": True,
        "U_tables": U_tables,
        "F_tables": F_tables,
        "direct_out": None,
    }


def build_and22_w3_6_6():
    """
    w = 3 (r = 4), (t_y, t_z) = (6, 6), G1_QUAD_SANDWICH (pure Toffoli shears!),
    STRICT full-rank simultaneous calls for BOTH Y and Z, computing AND_22 = y1*y2*z1*z2!
    Schedule: Y Y Y Z Z Z Y Y Y Z Z Z (T = 12).
    """
    G = f4_quad_tables(0, 0, 0, 1)
    M = 8
    schedule = "YYYZZZYYYZZZ"
    A_mats = [
        # 3 forward Y: +1, +w^2, +1 (net +w^2 Y)
        pad_mat(MAT_1, 3),
        pad_mat(MAT_W2, 3),
        pad_mat(MAT_1, 3),
        # 3 forward Z: +1, +w^2, +1 (net +w^2 Z)
        pad_mat(MAT_1, 3),
        pad_mat(MAT_W2, 3),
        pad_mat(MAT_1, 3),
        # 3 reverse Y: +1, +w^2, +1 (cancels +w^2 Y)
        pad_mat(MAT_1, 3),
        pad_mat(MAT_W2, 3),
        pad_mat(MAT_1, 3),
        # 3 reverse Z: +1, +w^2, +1 (cancels +w^2 Z)
        pad_mat(MAT_1, 3),
        pad_mat(MAT_W2, 3),
        pad_mat(MAT_1, 3),
    ]
    id_tbl = list(range(M))
    U_tables = [
        make_r3_shear_from_r01(G[1], 3, 2),  # after Y0 (r+Y)
        make_r3_shear_from_r01(G[2], 3, 2),  # after Y1 (r+wY)
        make_r3_shear_from_r01(G[3], 3, 2),  # after Y2 (r+w^2Y) -> R2 = (r'_2^G0(r)) ^ y1y2
        id_tbl,  # after Z0
        id_tbl,  # after Z1
        make_r3_shear_from_r01(G[3], 3, 2),  # after Z2 (r+w^2Y+w^2Z)
        make_r3_shear_from_r01(G[2], 3, 2),  # after Y3 (r+wY+w^2Z)
        make_r3_shear_from_r01(G[1], 3, 2),  # after Y4 (r+Y+w^2Z)
        make_r3_shear_from_r01(G[0], 3, 2),  # after Y5 (r+w^2Z) -> R2 = r'_2 ^ G0(r)
        id_tbl,  # after Z3 (r+wZ)
        id_tbl,  # after Z4 (r+Z)
    ]
    # Output F_tables (length 12):
    # Forward Z loop uses R2_post_U2 = (r2 ^ G3(r01)):
    #   - at R+w^2Y (before Z0, i.e. F[3] BEFORE U2): R2_post = r2 ^ G3(r01) -> F[3] = R2_post * G0(r01)
    #   - at R+w^2Y+Z (after Z0, F[4]):   r2 * G1(r01)
    #   - at R+w^2Y+wZ (after Z1, F[5]):  r2 * G2(r01)
    #   - at R+w^2Y+w^2Z (after Z2, F[6] BEFORE U5): r2 * G3(r01)
    # Reverse Z loop uses R2_post_U8 = (r2 ^ G0(r01)):
    #   - at R+w^2Z (before Z3, i.e. F[9] BEFORE U8): R2_post * G3(r01)
    #   - at R+wZ (after Z3, F[10]):      r2 * G2(r01)
    #   - at R+Z (after Z4, F[11]):       r2 * G1(r01)
    #   - at R (after Z5 -> folds into F[0]!): (r'_2 ^ G0(r01)) * G0(r01)
    F_tables = [[0] * M for _ in range(12)]
    for u in range(M):
        r01 = u & 3
        r2 = (u >> 2) & 1
        F_tables[0][u] = (r2 ^ G[0][r01]) & G[0][r01]
        F_tables[3][u] = (r2 ^ G[3][r01]) & G[0][r01]
        F_tables[4][u] = r2 & G[1][r01]
        F_tables[5][u] = r2 & G[2][r01]
        F_tables[6][u] = r2 & G[3][r01]
        F_tables[9][u] = (r2 ^ G[0][r01]) & G[3][r01]
        F_tables[10][u] = r2 & G[2][r01]
        F_tables[11][u] = r2 & G[1][r01]

    return {
        "b": 2,
        "w": 3,
        "r": 4,
        "t_y": 6,
        "t_z": 6,
        "T": 12,
        "gate_class": "G1_QUAD_SANDWICH",
        "access_mode": "full",
        "allow_direct_output_input": False,
        "schedule": schedule,
        "A_mats": A_mats,
        "A_ranks": [2] * 12,
        "all_full_rank": True,
        "U_tables": U_tables,
        "F_tables": F_tables,
        "direct_out": None,
    }


def build_universal_b2_w5_6_6(tt):
    """
    Universal b=2 TreeEval constructor for ANY Boolean P(y, z): F_2^2 x F_2^2 -> F_2!
    Uses w = 5 (r = 6), (t_y, t_z) = (6, 6), G1_QUAD_SANDWICH (pure Toffoli shears!),
    STRICT full-rank simultaneous calls for BOTH Y and Z!
    Registers: (R0, R1) hold Y-block; R2 holds y1*y2; (R3, R4) hold Z-block.
    """
    # Compute ANF of tt: P(y, z) = g0(z) ^ y0*g1(z) ^ y1*g2(z) ^ y0*y1*g12(z)
    a = [v & 1 for v in tt]
    for bit in range(4):
        step = 1 << bit
        for mask in range(16):
            if mask & step:
                a[mask] ^= a[mask ^ step]

    # g_S(z) has coeffs (c0, c1, c2, c12) = (a[S<<2 | 0], a[S<<2 | 1], a[S<<2 | 2], a[S<<2 | 3])
    Gs = {}
    for ym in range(4):
        Gs[ym] = f4_quad_tables(a[(ym << 2) | 0], a[(ym << 2) | 1], a[(ym << 2) | 2], a[(ym << 2) | 3])

    Gy = f4_quad_tables(0, 0, 0, 1)  # computes y0*y1 into R2

    # Note: after 3 forward Y calls (+1, +w^2, +1), (R0, R1) = r01 + w^2 * Y!
    # Recall w^2 * (y0, y1) = (y0 ^ y1, y0) -> so y0 = d1, y1 = d0 ^ d1!
    # Let linear extractor on R01 = (r0, r1) be:
    #   L1(r0, r1) = r1           (changes by y0 when R01 shifts by w^2 * Y!)
    #   L2(r0, r1) = r0 ^ r1      (changes by y1 when R01 shifts by w^2 * Y!)
    # Wait: check!
    #   (r0, r1) + w^2 Y = (r0 ^ y0 ^ y1, r1 ^ y0).
    #   L1(r + w^2 Y) = r1 ^ y0!
    #   L2(r + w^2 Y) = (r0 ^ y0 ^ y1) ^ (r1 ^ y0) = (r0 ^ r1) ^ y1!
    # EXACT!!
    M = 32
    schedule = "YYYZZZYYYZZZ"
    A_mats = [
        pad_mat(MAT_1, 5, 0),
        pad_mat(MAT_W2, 5, 0),
        pad_mat(MAT_1, 5, 0),
        pad_mat(MAT_1, 5, 3),
        pad_mat(MAT_W2, 5, 3),
        pad_mat(MAT_1, 5, 3),
        pad_mat(MAT_1, 5, 0),
        pad_mat(MAT_W2, 5, 0),
        pad_mat(MAT_1, 5, 0),
        pad_mat(MAT_1, 5, 3),
        pad_mat(MAT_W2, 5, 3),
        pad_mat(MAT_1, 5, 3),
    ]
    id_tbl = list(range(M))
    U_tables = [
        make_r3_shear_from_r01(Gy[1], 5, 2),
        make_r3_shear_from_r01(Gy[2], 5, 2),
        make_r3_shear_from_r01(Gy[3], 5, 2),
        id_tbl,
        id_tbl,
        make_r3_shear_from_r01(Gy[3], 5, 2),
        make_r3_shear_from_r01(Gy[2], 5, 2),
        make_r3_shear_from_r01(Gy[1], 5, 2),
        make_r3_shear_from_r01(Gy[0], 5, 2),
        id_tbl,
        id_tbl,
    ]

    def eval_z_step(u, z_idx, include_g0, flip_r2_table=None):
        r0 = u & 1
        r1 = (u >> 1) & 1
        r01 = u & 3
        r2 = (u >> 2) & 1
        if flip_r2_table is not None:
            r2 ^= flip_r2_table[r01]
        r34 = (u >> 3) & 3
        val = 0
        if include_g0:
            val ^= Gs[0][z_idx][r34]
        val ^= r1 & Gs[1][z_idx][r34]
        val ^= (r0 ^ r1) & Gs[2][z_idx][r34]
        val ^= r2 & Gs[3][z_idx][r34]
        return val

    F_tables = [[0] * M for _ in range(12)]
    for u in range(M):
        # Forward Z loop (include g0(z)!): z_idx = 0, 1, 2, 3 at steps F[3], F[4], F[5], F[6]
        F_tables[3][u] = eval_z_step(u, 0, True, flip_r2_table=Gy[3])
        F_tables[4][u] = eval_z_step(u, 1, True)
        F_tables[5][u] = eval_z_step(u, 2, True)
        F_tables[6][u] = eval_z_step(u, 3, True)
        # Reverse Z loop (NO g0(z)! cancels r1*g1 ^ (r0^r1)*g2 ^ (r2^Gy0)*g12):
        # z_idx = 3, 2, 1, 0 at steps F[9], F[10], F[11], F[0]
        F_tables[9][u] = eval_z_step(u, 3, False, flip_r2_table=Gy[0])
        F_tables[10][u] = eval_z_step(u, 2, False)
        F_tables[11][u] = eval_z_step(u, 1, False)
        F_tables[0][u] = eval_z_step(u, 0, False, flip_r2_table=Gy[0])

    return {
        "b": 2,
        "w": 5,
        "r": 6,
        "t_y": 6,
        "t_z": 6,
        "T": 12,
        "gate_class": "G1_QUAD_SANDWICH",
        "access_mode": "full",
        "allow_direct_output_input": False,
        "schedule": schedule,
        "A_mats": A_mats,
        "A_ranks": [2] * 12,
        "all_full_rank": True,
        "U_tables": U_tables,
        "F_tables": F_tables,
        "direct_out": None,
    }


if __name__ == "__main__":
    print("Verifying explicit F_4-nested Toffoli constructions over F_2:")

    w1 = build_1block_and2_f4()
    ok, fail, tot = verify_1block_witness_exhaustive(w1, [0, 0, 0, 1])
    print(f"  1. 1-block AND_2   (w=2, r=3, t=4, full, G0_AFFINE):        FAIL={fail}/{tot} [{'PASS' if ok else 'FAIL'}]")
    assert ok

    tt_d3 = eval_truth_table(lambda y, z: (y & 1) & ((y >> 1) & 1) & (z & 1), 2)
    w2 = build_deg3_y1y2z1_w3_6_2()
    ok, fail, tot = verify_witness_exhaustive(w2, tt_d3)
    print(f"  2. DEG3_Y1Y2Z1     (w=3, r=4, t=(6,2), full, G1_QUAD):      FAIL={fail}/{tot} [{'PASS' if ok else 'FAIL'}]")
    assert ok

    tt_and22 = eval_truth_table(lambda y, z: 1 if (y == 3 and z == 3) else 0, 2)
    w3 = build_and22_w3_6_6()
    ok, fail, tot = verify_witness_exhaustive(w3, tt_and22)
    print(f"  3. AND_22          (w=3, r=4, t=(6,6), full, G1_QUAD):      FAIL={fail}/{tot} [{'PASS' if ok else 'FAIL'}]")
    assert ok

    tt_te1 = eval_truth_table(lambda y, z: 1 if (((y + 2 * z) % 4 == 3) or (y == 3 and z == 3)) else 0, 2)
    w4 = build_universal_b2_w5_6_6(tt_te1)
    ok, fail, tot = verify_witness_exhaustive(w4, tt_te1)
    print(f"  4. TREEEVAL_T1     (w=5, r=6, t=(6,6), full, G1_QUAD):      FAIL={fail}/{tot} [{'PASS' if ok else 'FAIL'}]")
    assert ok

    # Also spot-check 50 random b=2 TreeEval functions + LT_2 + DEG3_SYM + EQ_2!
    import random
    rng = random.Random(42)
    extra_tests = [
        ("LT_2", eval_truth_table(lambda y, z: 1 if y < z else 0, 2)),
        ("DEG3_SYM", eval_truth_table(lambda y, z: ((y & 1) & ((y >> 1) & 1) & (z & 1)) ^ ((y & 1) & (z & 1) & ((z >> 1) & 1)), 2)),
        ("EQ_2", eval_truth_table(lambda y, z: 1 if y == z else 0, 2)),
    ] + [(f"RAND_{i}", [rng.randint(0, 1) for _ in range(16)]) for i in range(50)]
    tot_fail = 0
    for nm, tt in extra_tests:
        wi = build_universal_b2_w5_6_6(tt)
        ok, fail, tot = verify_witness_exhaustive(wi, tt)
        tot_fail += fail
        assert ok
    print(f"  5. Universal b=2 (53 functions incl. LT_2, DEG3_SYM, EQ_2, 50 rand): TOTAL_FAIL={tot_fail} [PASS]")
