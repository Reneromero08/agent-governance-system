import Verify
open Lean

def traceTo (env : Environment) (root goal : Name) : IO Unit := do
  let mut queue := #[root]
  let mut cursor := 0
  let mut parent : Std.HashMap Name Name := {}
  parent := parent.insert root root
  while cursor < queue.size do
    let n := queue[cursor]!
    cursor := cursor + 1
    if n == goal then
      let mut path := [n]
      let mut k := n
      while k != root do
        k := parent[k]!
        path := k :: path
      IO.println (String.intercalate " -> " (path.map Name.toString))
      return
    if let some ci := env.find? n then
      if let some val := ci.value? (allowOpaque := true) then
        for dep in val.getUsedConstants do
          unless parent.contains dep do
            parent := parent.insert dep n
            queue := queue.push dep
  IO.println s!"No value path {root} -> {goal} in {cursor} nodes"

run_cmd do
  let env ← getEnv
  traceTo env ``Theorems.abc ``AdelicModel.nonempty
  traceTo env ``Theorems.riemannHypothesis ``AdelicModel.nonempty
