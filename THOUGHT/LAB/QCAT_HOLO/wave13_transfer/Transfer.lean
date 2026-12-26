-- Compiled together with the checked Wave 7 GR source by FormalGen.
namespace QCHTransfer

-- Exact observation model. Coordinate intervals are closed and independent.
def canRead {I : Type} (r : Int) (x y : I -> Int) : Prop :=
  forall i, x i - r <= y i /\ y i <= x i + r

def gap (a b : Int) : Int := max (a - b) (b - a)

theorem overlap_iff {I : Type} (r : Int) (hr : 0 <= r) (x z : I -> Int) :
    (Exists fun y => canRead r x y /\ canRead r z y) <->
    forall i, gap (x i) (z i) <= 2*r := by
  constructor
  . rintro ⟨y, h, k⟩ i
    have hx := h i
    have hz := k i
    unfold gap
    omega
  . intro close
    refine ⟨fun i => max (x i - r) (z i - r), ?_, ?_⟩
    all_goals
      intro i
      have h := close i
      unfold gap at h
      dsimp
      omega

theorem coverage_iff {S I A : Type} (f : S -> I -> Int) (question : S -> A)
    (r : Int) (hr : 0 <= r) :
    (forall a b y, canRead r (f a) y -> canRead r (f b) y -> question a = question b) <->
    (forall a b, question a ≠ question b -> Exists fun j => 2*r < gap (f a j) (f b j)) := by
  constructor
  . intro recovers a b different
    apply Classical.byContradiction
    intro noGap
    have bound : forall j, gap (f a j) (f b j) <= 2*r := by
      intro j
      exact Int.le_of_not_gt (fun h => noGap ⟨j,h⟩)
    obtain ⟨y, hx, hz⟩ := (overlap_iff r hr (f a) (f b)).mpr bound
    exact different (recovers a b y hx hz)
  . intro covers a b y hx hz
    apply Classical.byContradiction
    intro different
    obtain ⟨j, h⟩ := covers a b different
    have bound := (overlap_iff r hr (f a) (f b)).mp ⟨y,hx,hz⟩ j
    omega

theorem coordinate_error (a b x y e : Int)
    (ha : a-e <= x /\ x <= a+e) (hb : b-e <= y /\ y <= b+e) :
    gap a b - 2*e <= gap x y /\ gap x y <= gap a b + 2*e := by
  unfold gap
  omega

-- A minimum of maxima can be certified by the two extremal witnesses.
-- This statement leaves no assumption about the sign of the true answer.
def marginWitness {P I : Type} (g : P -> I -> Int) (m : Int) : Prop :=
  (forall p, Exists fun j => m <= g p j) /\ (Exists fun p => forall j, g p j <= m)

theorem margin_error {P I : Type} (u v : P -> I -> Int) (obs target e : Int)
    (a : marginWitness u obs) (b : marginWitness v target)
    (error : forall p j, u p j - e <= v p j /\ v p j <= u p j + e) :
    obs-e <= target /\ target <= obs+e := by
  obtain ⟨p,hp⟩ := a.2
  obtain ⟨q,hq⟩ := b.2
  obtain ⟨i,hi⟩ := a.1 q
  obtain ⟨j,hj⟩ := b.1 p
  have ep := error p j
  have eq := error q i
  have h := hp j
  have k := hq i
  omega

theorem sign_certificate (obs e : Int) (he : 0 <= e) :
    (0 < obs-e -> forall t, (obs-e <= t /\ t <= obs+e) -> 0 < t) /\
    (obs+e <= 0 -> forall t, (obs-e <= t /\ t <= obs+e) -> t <= 0) := by
  have yes := QCatHoloV7GR.thm10_null_sphere_interval_certification obs e 0 he
  have no := QCatHoloV7GR.thm10_null_sphere_interval_certification (-obs) e (-1) he
  constructor
  . exact yes.1
  . intro h t ht
    have hn := no.1 (by omega) (-t) (by omega)
    omega

theorem refuse (obs e : Int) (left : obs-e <= 0) (right : 0 < obs+e) :
    (obs-e <= 0 /\ 0 <= obs+e) /\ (obs-e <= 1 /\ 1 <= obs+e) := by
  omega

end QCHTransfer
