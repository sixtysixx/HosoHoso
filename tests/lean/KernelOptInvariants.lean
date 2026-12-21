import Lean

open Lean

structure AbbaEntry where
  model : String
  wave : String
  baseline : List Nat
  candidate : List Nat
  baselineMedian : Nat
  candidateMedian : Nat
  kept : Bool
  bitwise : Bool
  parityNote : String
  note : String

def fail {α : Type} (msg : String) : IO α := do
  IO.println ("LEAN_FAIL " ++ msg)
  IO.Process.exit 1

def getField (j : Json) (k : String) : IO Json :=
  match j.getObjVal? k with
  | .ok v => pure v
  | .error _ => fail s!"missing field '{k}'"

def getStr (j : Json) (k : String) : IO String := do
  let v ← getField j k
  match v.getStr? with
  | .ok s => pure s
  | .error _ => fail s!"field '{k}' must be a string"

def getNat (j : Json) (k : String) : IO Nat := do
  let v ← getField j k
  match v.getNat? with
  | .ok n => pure n
  | .error _ => fail s!"field '{k}' must be a natural number"

def getBool (j : Json) (k : String) : IO Bool := do
  let v ← getField j k
  match v.getBool? with
  | .ok b => pure b
  | .error _ => fail s!"field '{k}' must be a bool"

def getNatList (j : Json) (k : String) : IO (List Nat) := do
  let v ← getField j k
  match v.getArr? with
  | .error _ => fail s!"field '{k}' must be an array"
  | .ok arr =>
    let mut out : List Nat := []
    for item in arr do
      match item.getNat? with
      | .ok n => out := out ++ [n]
      | .error _ => fail s!"field '{k}' must contain natural numbers"
    pure out

def getOptionalStr (j : Json) (k : String) : IO String := do
  match j.getObjVal? k with
  | .error _ => pure ""
  | .ok v =>
    match v.getStr? with
    | .ok s => pure s
    | .error _ => fail s!"field '{k}' must be a string"

def insertNat (v : Nat) : List Nat → List Nat
  | [] => [v]
  | y :: ys => if v ≤ y then v :: y :: ys else y :: insertNat v ys

def sortNat (xs : List Nat) : List Nat :=
  xs.foldl (fun acc x => insertNat x acc) []

def medianOf (xs : List Nat) : Option Nat :=
  let n := xs.length
  if n == 0 then none
  else if n % 2 == 1 then xs.get? (n / 2)
  else
    match xs.get? (n / 2 - 1), xs.get? (n / 2) with
    | some a, some b => some ((a + b) / 2)
    | _, _ => none

def parseEntry (j : Json) : IO AbbaEntry := do
  let model ← getStr j "model"
  let wave ← getStr j "wave"
  let baseline ← getNatList j "baseline_milli"
  let candidate ← getNatList j "candidate_milli"
  let baselineMedian ← getNat j "baseline_median_milli"
  let candidateMedian ← getNat j "candidate_median_milli"
  let kept ← getBool j "kept"
  let bitwise ← getBool j "bitwise_identical"
  let parityNote ← getOptionalStr j "parity_note"
  let note ← getOptionalStr j "note"
  pure {
    model := model, wave := wave, baseline := baseline, candidate := candidate,
    baselineMedian := baselineMedian, candidateMedian := candidateMedian,
    kept := kept, bitwise := bitwise, parityNote := parityNote, note := note
  }

def checkSamples (label : String) (xs : List Nat) : IO Unit := do
  if xs.isEmpty then fail s!"{label}: sample list must not be empty"
  if xs.any (fun x => x == 0) then fail s!"{label}: samples must be positive"

def checkEntry (e : AbbaEntry) : IO Unit := do
  if e.model.isEmpty then fail "model name must not be empty"
  if e.wave.isEmpty then fail s!"{e.model}: wave must not be empty"
  checkSamples s!"{e.model}/{e.wave}/baseline" e.baseline
  checkSamples s!"{e.model}/{e.wave}/candidate" e.candidate
  match medianOf (sortNat e.baseline) with
  | none => fail s!"{e.model}/{e.wave}: empty baseline"
  | some med =>
    if med != e.baselineMedian then
      fail s!"{e.model}/{e.wave}: baseline median {e.baselineMedian} != computed {med}"
  match medianOf (sortNat e.candidate) with
  | none => fail s!"{e.model}/{e.wave}: empty candidate"
  | some med =>
    if med != e.candidateMedian then
      fail s!"{e.model}/{e.wave}: candidate median {e.candidateMedian} != computed {med}"
  if e.kept then
    if e.candidateMedian <= e.baselineMedian then
      fail s!"{e.model}/{e.wave}: kept entry must improve median speed"
    if !e.bitwise && e.parityNote.isEmpty then
      fail s!"{e.model}/{e.wave}: non-bitwise kept entry must document parity_note"

def main (args : List String) : IO UInt32 := do
  let path := match args with
    | p :: _ => p
    | [] => "data/benchmarks/kernel-abba-2026-12-20.json"
  let text ← IO.FS.readFile path
  let root ← match Json.parse text with
    | .ok j => pure j
    | .error e => fail s!"invalid JSON in {path}: {e}"
  let schema ← getStr root "schema"
  if schema != "hosohoso-kernel-abba-v1" then
    fail s!"unsupported schema '{schema}'"
  let arrV ← getField root "entries"
  let arr ← match arrV.getArr? with
    | .ok a => pure a
    | .error _ => fail "entries must be an array"
  if arr.isEmpty then fail "entries must not be empty"
  let mut entries : List AbbaEntry := []
  for item in arr do
    let e ← parseEntry item
    checkEntry e
    entries := entries ++ [e]
  let kept := entries.foldl (fun n e => if e.kept then n + 1 else n) 0
  IO.println s!"LEAN_KERNEL_OPT_OK {entries.length} entries, {kept} kept"
  pure 0
