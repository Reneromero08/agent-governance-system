import Std
set_option autoImplicit false
namespace FormalGen.Point

-- Archived sufficient inputs. The first coordinate is bytes of working
-- set on Ryzen, bytes of tape (half the working set) on Phenom.
def latencySweep : List (Rat × Rat) :=
  [(256,17126953/1000000),(512,24570312/1000000),(1024,50296875/1000000),
   (2048,113890625/1000000),(4096,2150625/10000),(16384,8348125/10000),
   (32768,16465/10),(65536,369075/100),(262144,149295/10),(524288,34410),
   (1048576,78810),(4194304,338661),(16777216,1257001),(50331648,19860490)]

def thicknessSweep : List (Rat × Rat) :=
  [(256,1205042/1000000),(512,1564301/1000000),(1024,1326999/1000000),
   (2048,901633/1000000),(4096,1239585/1000000),(16384,585162/1000000),
   (32768,890964/1000000),(65536,2589959/1000000),(262144,2832093/1000000),
   (524288,2388901/1000000),(2097152,2512641/1000000),(8388608,2158381/1000000)]

def latencyTerms (bytes : Rat) : List Rat :=
  [1, bytes/64, max 0 ((bytes-32768)/64), max 0 ((bytes-524288)/64), max 0 ((bytes-33554432)/64)]

def stepTerms (tape : Rat) : List Rat :=
  [1, if 2*tape > 65536 then 1 else 0, if 2*tape > 524288 then 1 else 0,
   if 2*tape > 6291456 then 1 else 0]

def cacheDot (x y : List Rat) : Rat := (List.zipWith (· * ·) x y).sum

-- Check all normal equations, then the rounded coefficient of determination.
def cacheFit (rows : List (Rat × Rat)) (terms : Rat → List Rat) (coeff : List Rat) (r2 : Rat) : Bool :=
  let y := rows.map Prod.snd
  let x := rows.map (fun row => terms row.1)
  let err := List.zipWith (fun v row => v - cacheDot row coeff) y x
  let rss := cacheDot err err
  let tss := cacheDot y y - y.sum^2 / y.length
  let diff := 2 * 10^6 * (r2 * tss - (tss - rss))
  x.all (fun row => row.length == coeff.length) &&
  (List.range coeff.length).all (fun i => cacheDot err (x.map (fun row => row[i]?.getD 0)) == 0) &&
  decide (0 < tss ∧ -tss < diff ∧ diff < tss)

def eh09Timing (bytes erased cycles failures outBytes a b c d e r2 : Rat) : Prop :=
  erased = 0 ∧ failures = 0 ∧ bytes = outBytes ∧ (bytes, cycles) ∈ latencySweep ∧
  r2 = 999998/1000000 ∧ cacheFit latencySweep latencyTerms [a,b,c,d,e] r2 = true

def eh09Thickness (bytes value failures a b c d r2 logL1 area : Rat) : Prop :=
  failures = 0 ∧ (bytes/2, value) ∈ thicknessSweep ∧
  logL1 = 154418/1000000 ∧ area = 169104/1000000 ∧ r2 = 896007/1000000 ∧ area < r2 ∧
  cacheFit thicknessSweep stepTerms [a,b,c,d] r2 = true

end FormalGen.Point
