import Std
set_option autoImplicit false
namespace FormalGen.Point

-- SHA-256 and Ed25519 are replayed in Python. The kernel checks the exact
-- 256-bit wire encodings and the parent-specific outputs of that fixture.
def tapeReceipt : Rat := 0xb71f876a6778f83daf38a7960a02719c75bf935e7b33a21eab311c44ed9c442c / 2^256
def tapeHash : Rat := 0xfd4c55f0c4808b0502e8d88b84c84f80e38b4c8cd3541c5a7a328c41b924f945 / 2^256
def weightHash : Rat := 0x693e5f0f347a5d70acbb7baaab9beb988301b3e9588e32c73d7dcdfb7b2c4604 / 2^256
def holoReceipt : Rat := 0x0cbfbd0b95bc0b137994820e3388b2b43712cce0c026e4e61558f5f77572be64 / 2^256
def directBundle : Rat := 0xa7aeef327c81e600c54f4060edc6c07f155cd6f3aaf8d824e091652c9efb80d6 / 2^256
def holoBundle : Rat := 0xcfd5eb4a7d9a8619aed1ceb7a69819de5c7502518ac20ef2725f8fe5dcd7eb08 / 2^256

def tapeWord : Nat := 0xAAAAAAAAAAAAAAAA
def custodyXor (occupancy entropy receipt substrate residual restored : Rat) : Prop :=
  occupancy * 64 = ((List.range 64).filter (fun k => tapeWord.testBit k)).length ∧
  entropy = 4 ∧ receipt = tapeReceipt ∧ substrate = tapeHash ∧
  residual = 0 ∧ restored = 1 ∧
  (List.range (2^4)).all (fun k =>
    let mixed := tapeWord ^^^ (k+1)
    mixed != tapeWord && (mixed ^^^ (k+1)) == tapeWord) = true

abbrev custodyBorrow (parent substrate fraction carried fingerprint gib : Rat) : Prop :=
  parent = tapeReceipt ∧ substrate = tapeHash ∧ fraction = 1/4 ∧
  carried = parent ∧ fingerprint = weightHash ∧ gib * 2^30 = 256 * fraction

abbrev custodyReturn (parent fingerprint gib child fidelity budget identical : Rat) : Prop :=
  parent = tapeReceipt ∧ fingerprint = weightHash ∧ gib * 2^30 = 64 ∧
  child = holoReceipt ∧ child ≠ parent ∧ fidelity = 1 ∧ budget = 120 ∧ identical = 1

def custodyFused (parent substrate fraction child fidelity budget identical : Rat) : Prop :=
  custodyBorrow parent substrate fraction parent weightHash (64 / 2^30) ∧
  custodyReturn parent weightHash (64 / 2^30) child fidelity budget identical

def custodyBundle (parent messages receipt valid reused : Rat) : Prop :=
  messages = 42 ∧ valid = 1 ∧ reused = 0 ∧ directBundle ≠ holoBundle ∧
  ((parent = tapeReceipt ∧ receipt = directBundle) ∨ (parent = holoReceipt ∧ receipt = holoBundle))

end FormalGen.Point
