import Lean

open Lean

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

def getNonEmptyStr (j : Json) (k : String) : IO String := do
  let s ← getStr j k
  if s.isEmpty then fail s!"field '{k}' must not be empty"
  pure s

def getNat (j : Json) (k : String) : IO Nat := do
  let v ← getField j k
  match v.getNat? with
  | .ok n => pure n
  | .error _ => fail s!"field '{k}' must be a natural number"

def getNum (j : Json) (k : String) : IO Float := do
  let v ← getField j k
  match v.getNum? with
  | .ok n => pure n.toFloat
  | .error _ => fail s!"field '{k}' must be a number"

def getBool (j : Json) (k : String) : IO Bool := do
  let v ← getField j k
  match v.getBool? with
  | .ok b => pure b
  | .error _ => fail s!"field '{k}' must be a bool"

def getArr (j : Json) (k : String) : IO (Array Json) := do
  let v ← getField j k
  match v.getArr? with
  | .ok a => pure a
  | .error _ => fail s!"field '{k}' must be an array"

def getObj (j : Json) (k : String) : IO (Lean.RBNode String (fun _ => Json)) := do
  let v ← getField j k
  match v.getObj? with
  | .ok o => pure o
  | .error _ => fail s!"field '{k}' must be an object"

def optNum (j : Json) (k : String) : IO (Option Float) := do
  match j.getObjVal? k with
  | .error _ => pure none
  | .ok v =>
    match v with
    | .null => pure none
    | _ =>
      match v.getNum? with
      | .ok n => pure (some n.toFloat)
      | .error _ => fail s!"field '{k}' must be a number or null"

def tiersRank (dt : String) : Option Nat :=
  match dt with
  | "Q2_0" => some 0
  | "Q4_0" => some 1
  | "Q8_0" => some 2
  | "F16" => some 3
  | "BF16" => some 4
  | "F32" => some 5
  | _ => none

def sharedDtypes : List String := ["Q8_0", "BF16", "F16", "F32"]

def checkTiers (tiers : List String) (maxDtype : String) : IO Unit := do
  match tiers.getLast?, tiersRank maxDtype with
  | none, _ => fail "tiers must not be empty"
  | _, none => fail s!"unknown max_dtype '{maxDtype}'"
  | some last, some _ =>
    if last != maxDtype then fail s!"last tier '{last}' != max_dtype '{maxDtype}'"
  let mut prev : Option Nat := none
  for t in tiers do
    match tiersRank t with
    | none => fail s!"unknown dtype tier '{t}'"
    | some r =>
      match prev with
      | none => pure ()
      | some p =>
        if r <= p then fail s!"tiers are not strictly ordered at '{t}'"
      prev := some r

def bumpHist (hist : List (String × Nat)) (dt : String) : List (String × Nat) :=
  if hist.any (fun (k, _) => k == dt) then
    hist.map (fun (k, n) => if k == dt then (k, n + 1) else (k, n))
  else
    hist ++ [(dt, 1)]

def checkDrift (root : Json) (nLayers : Nat) (maxQuantMse : Float) (strict : Bool) : IO Unit := do
  let drift ← getField root "drift"
  let samples ← getNat drift "samples_per_layer"
  if samples == 0 then fail "samples_per_layer must be > 0"
  let seedV ← getField drift "seed"
  match seedV.getNum? with
  | .ok _ => pure ()
  | .error _ => fail "drift.seed must be a number"
  let _ ← getNonEmptyStr drift "reference"
  let _ ← getNonEmptyStr drift "candidate"
  let mse ← getNum drift "mse"
  if mse < 0.0 then fail "drift.mse must be >= 0"
  let mx ← getNum drift "max_abs_err"
  if mx < 0.0 then fail "drift.max_abs_err must be >= 0"
  let cos ← getNum drift "cosine_similarity"
  if cos < -1.0 || cos > 1.0 then fail "drift.cosine_similarity outside [-1, 1]"
  if strict && mse > maxQuantMse then
    fail s!"strict proof drift mse {mse} exceeds max_quant_mse {maxQuantMse}"
  let layers ← getArr drift "layers"
  if layers.size != nLayers then
    fail s!"drift layers {layers.size} != layer count {nLayers}"
  let mut i := 0
  for item in layers do
    let l ← getNat item "layer"
    if l != i then fail s!"drift layer index {l} != {i}"
    let lmse ← getNum item "mse"
    if lmse < 0.0 then fail s!"drift layer {i}: mse < 0"
    let lmx ← getNum item "max_abs_err"
    if lmx < 0.0 then fail s!"drift layer {i}: max_abs_err < 0"
    let lcos ← getNum item "cosine_similarity"
    if lcos < -1.0 || lcos > 1.0 then fail s!"drift layer {i}: cosine outside [-1, 1]"
    if strict && lmse > maxQuantMse then
      fail s!"strict proof layer {i} mse {lmse} exceeds max_quant_mse {maxQuantMse}"
    i := i + 1

def checkLayers (root : Json) (tiers : List String)
    (sharedDtype : String) : IO (Nat × Nat × Nat) := do
  let layers ← getArr root "layers"
  if layers.isEmpty then fail "layers must not be empty"
  let mut i := 0
  let mut nEmbd : Option Nat := none
  let mut eCount : Option Nat := none
  let mut sharedTotal := 0
  let mut routedTotal := 0
  let mut hist : List (String × Nat) := []
  for layer in layers do
    let idx ← getNat layer "layer"
    if idx != i then fail s!"layer index {idx} != {i}"
    let shared ← getField layer "shared"
    let sw ← getNat shared "width"
    if sw == 0 then fail s!"layer {i}: shared width must be > 0"
    let sElems ← getNat shared "elements"
    let denom := 3 * sw
    if sElems % denom != 0 then
      fail s!"layer {i}: shared elements {sElems} not divisible by 3*width {denom}"
    let embd := sElems / denom
    if embd == 0 then fail s!"layer {i}: derived embedding length is 0"
    match nEmbd with
    | none => nEmbd := some embd
    | some prev =>
      if prev != embd then fail s!"layer {i}: embedding length {embd} != {prev}"
    let sBytes ← getNat shared "bytes"
    if sBytes == 0 then fail s!"layer {i}: shared bytes must be > 0"
    let sdt ← getNonEmptyStr shared "dtype"
    if sdt != sharedDtype then
      fail s!"layer {i}: shared dtype '{sdt}' != '{sharedDtype}'"
    let experts ← getArr layer "experts"
    if experts.isEmpty then fail s!"layer {i}: experts must not be empty"
    match eCount with
    | none => eCount := some experts.size
    | some prev =>
      if prev != experts.size then
        fail s!"layer {i}: expert count {experts.size} != {prev}"
    let mut j := 0
    let mut padWidth : Option Nat := none
    let mut layerRouted := 0
    let mut firstDt : Option String := none
    let mut allSame := true
    for expert in experts do
      let eidx ← getNat expert "expert"
      if eidx != j then fail s!"layer {i}: expert index {eidx} != {j}"
      let dt ← getNonEmptyStr expert "dtype"
      if !tiers.contains dt then
        fail s!"layer {i} expert {j}: dtype '{dt}' not in tiers"
      hist := bumpHist hist dt
      match firstDt with
      | none => firstDt := some dt
      | some f =>
        if f != dt then allSame := false
      let cnt ← getNat expert "count"
      if cnt == 0 then fail s!"layer {i} expert {j}: count must be > 0"
      let pw ← getNat expert "padded_width"
      if pw == 0 then fail s!"layer {i} expert {j}: padded_width must be > 0"
      match padWidth with
      | none => padWidth := some pw
      | some prev =>
        if prev != pw then
          fail s!"layer {i} expert {j}: padded_width {pw} != {prev}"
      let elems ← getNat expert "elements"
      if elems != 3 * embd * pw then
        fail s!"layer {i} expert {j}: elements {elems} != 3*{embd}*{pw}"
      let bytes ← getNat expert "bytes"
      if bytes == 0 then fail s!"layer {i} expert {j}: bytes must be > 0"
      let _ ← getNum expert "score"
      layerRouted := layerRouted + bytes
      j := j + 1
    let lBytes ← getNat layer "bytes"
    if lBytes != sBytes + layerRouted then
      fail s!"layer {i}: bytes {lBytes} != shared + routed {sBytes + layerRouted}"
    let layout ← getNonEmptyStr layer "tensor_layout"
    let expected := if allSame then "fused" else "per_expert"
    if layout != expected then
      fail s!"layer {i}: tensor_layout '{layout}' != '{expected}'"
    sharedTotal := sharedTotal + sBytes
    routedTotal := routedTotal + layerRouted
    i := i + 1
  let declaredShared ← getNat root "shared_bytes"
  if declaredShared != sharedTotal then
    fail s!"shared_bytes {declaredShared} != sum of layers {sharedTotal}"
  let declaredRouted ← getNat root "routed_bytes"
  if declaredRouted != routedTotal then
    fail s!"routed_bytes {declaredRouted} != sum of experts {routedTotal}"
  let nLayers := layers.size
  let eN ← match eCount with
    | some n => pure n
    | none => fail "no experts"
  let histObj ← getObj root "dtype_histogram"
  let declared ← Lean.RBNode.foldM (fun (acc : List (String × Nat)) (k : String) (v : Json) => do
    let n ← match v.getNat? with
      | .ok n => pure n
      | .error _ => fail s!"dtype_histogram '{k}' must be a natural number"
    if n == 0 then fail s!"dtype_histogram '{k}' must be > 0"
    if !tiers.contains k then fail s!"dtype_histogram unknown dtype '{k}'"
    pure (acc ++ [(k, n)])) [] histObj
  if declared.isEmpty then fail "dtype_histogram must not be empty"
  for (k, n) in declared do
    let computed := hist.foldl (fun acc (hk, hn) => if hk == k then hn else acc) 0
    if computed != n then
      fail s!"dtype_histogram '{k}' declared {n} != counted {computed}"
  for (k, _) in hist do
    if !(declared.any (fun (dk, _) => dk == k)) then
      fail s!"dtype_histogram missing counted dtype '{k}'"
  let histTotal := declared.foldl (fun acc (_, n) => acc + n) 0
  if histTotal != nLayers * eN then
    fail s!"dtype_histogram total {histTotal} != {nLayers}*{eN}"
  pure (nLayers, eN, sharedTotal + routedTotal)

def checkManifest (root : Json) : IO Unit := do
  let fmt ← getNonEmptyStr root "format"
  if fmt != "hosoforge.allocation.v1" then
    fail s!"unsupported format '{fmt}'"
  let _ ← getNonEmptyStr root "path"
  let budget ← optNum root "budget_bytes"
  match budget with
  | some b =>
    if b <= 0.0 then fail s!"budget_bytes must be positive, got {b}"
  | none => pure ()
  let total ← getNat root "total_bytes"
  if total == 0 then fail "total_bytes must be > 0"
  let within ← getBool root "within_budget"
  if !within then fail "within_budget must be true"
  match budget with
  | some b =>
    if (total.toFloat) > b then
      fail s!"total_bytes {total} exceeds budget {b}"
  | none => pure ()
  let before ← getNat root "file_size_before"
  if before == 0 then fail "file_size_before must be > 0"
  let after ← getNat root "file_size_after"
  if after == 0 then fail "file_size_after must be > 0"
  let tdb ← getNat root "tensor_data_bytes"
  if tdb == 0 then fail "tensor_data_bytes must be > 0"
  let _ ← getNat root "fixed_overhead_bytes"
  let sharedDtype ← getNonEmptyStr root "shared_dtype"
  if !sharedDtypes.contains sharedDtype then
    fail s!"unknown shared_dtype '{sharedDtype}'"
  let maxDtype ← getNonEmptyStr root "max_dtype"
  let tierArr ← getArr root "tiers"
  let mut tiers : List String := []
  for item in tierArr do
    match item.getStr? with
    | .ok s => tiers := tiers ++ [s]
    | .error _ => fail "tiers entries must be strings"
  checkTiers tiers maxDtype
  let strict ← getBool root "strict_proof"
  let maxQuantMse ← getNum root "max_quant_mse"
  if maxQuantMse < 0.0 then fail "max_quant_mse must be >= 0"
  let (nLayers, _eCount, _dataBytes) ← checkLayers root tiers sharedDtype
  checkDrift root nLayers maxQuantMse strict
  let _ ← getObj root "memory"
  pure ()

def main (args : List String) : IO UInt32 := do
  let path ← match args with
    | p :: _ => pure p
    | [] => fail "usage: AllocationInvariants.lean <manifest.json>"
  let text ← IO.FS.readFile path
  let root ← match Json.parse text with
    | .ok j => pure j
    | .error e => fail s!"invalid JSON: {e}"
  checkManifest root
  IO.println "LEAN_ALLOCATION_OK"
  pure 0
