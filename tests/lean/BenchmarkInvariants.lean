import Init

structure ModelLine where
  tag : String
  status : String

structure ScoreLine where
  tag : String
  correct : Nat
  scored : Nat
  milli : Nat

structure AccuracyLine where
  tag : String
  bench : String
  correct : Nat
  scored : Nat
  milli : Nat

structure SpeedSamples where
  tag : String
  samples : List Nat

structure ReportLine where
  tag : String
  bench : String
  milli : Nat

structure FactsState where
  meta : Option Nat := none
  models : List ModelLine := []
  accuracies : List AccuracyLine := []
  tools : List ScoreLine := []
  speedSamples : List SpeedSamples := []
  speedMedians : List (String × Nat) := []
  visions : List (String × Nat × Nat) := []
  reportAccuracies : List ReportLine := []

def fail {α : Type} (msg : String) : IO α := do
  IO.println ("LEAN_FAIL " ++ msg)
  IO.Process.exit 1

def parseNat (s : String) (what : String) : IO Nat :=
  match s.toNat? with
  | some n => pure n
  | none => fail s!"bad {what}: '{s}'"

def parseNats (what : String) : List String → IO (List Nat)
  | [] => pure []
  | s :: rest => do
      let n ← parseNat s what
      let ns ← parseNats what rest
      pure (n :: ns)

def parseLines : List String → FactsState → IO FactsState
  | [], st => pure st
  | line :: rest, st => do
      let t := line.trim
      if t.isEmpty then
        parseLines rest st
      else
        let fields := t.splitOn "\t"
        match fields with
        | ["meta", "models", nStr] =>
            let n ← parseNat nStr "meta models"
            match st.meta with
            | some _ => fail "duplicate meta models line"
            | none => parseLines rest { st with meta := some n }
        | ["model", tag, status] =>
            if status != "ok" && status != "partial" && status != "failed" && status != "skipped" then
              fail s!"invalid status for model {tag}: '{status}'"
            else
              parseLines rest { st with models := st.models ++ [{ tag := tag, status := status }] }
        | ["accuracy", tag, bench, cStr, sStr, mStr] => do
            let correct ← parseNat cStr "accuracy correct"
            let scored ← parseNat sStr "accuracy scored"
            let milli ← parseNat mStr "accuracy milli"
            parseLines rest { st with
              accuracies := st.accuracies ++ [{ tag := tag, bench := bench, correct := correct, scored := scored, milli := milli }] }
        | ["tool", tag, cStr, sStr, mStr] => do
            let correct ← parseNat cStr "tool correct"
            let scored ← parseNat sStr "tool scored"
            let milli ← parseNat mStr "tool accuracy_milli"
            parseLines rest { st with
              tools := st.tools ++ [{ tag := tag, correct := correct, scored := scored, milli := milli }] }
        | "speed_samples" :: tag :: sampleStrs => do
            let samples ← parseNats "speed sample" sampleStrs
            parseLines rest { st with
              speedSamples := st.speedSamples ++ [{ tag := tag, samples := samples }] }
        | ["speed_median", tag, mStr] => do
            let milli ← parseNat mStr "speed_median"
            parseLines rest { st with speedMedians := st.speedMedians ++ [(tag, milli)] }
        | ["vision", tag, aStr, bStr] => do
            let a ← parseNat aStr "vision flag"
            let b ← parseNat bStr "vision flag"
            parseLines rest { st with visions := st.visions ++ [(tag, a, b)] }
        | ["report_accuracy", tag, bench, mStr] => do
            let milli ← parseNat mStr "report accuracy_milli"
            parseLines rest { st with
              reportAccuracies := st.reportAccuracies ++ [{ tag := tag, bench := bench, milli := milli }] }
        | ["not_measured", _tag, _item] =>
            parseLines rest st
        | _ => fail s!"unknown or malformed line: {t}"

def checkUniqueTags (seen : List String) : List ModelLine → IO Unit
  | [] => pure ()
  | m :: ms =>
      if seen.any (fun t => t == m.tag) then
        fail s!"duplicate model tag: {m.tag}"
      else
        checkUniqueTags (m.tag :: seen) ms

def checkAccuracyLines : List AccuracyLine → IO Unit
  | [] => pure ()
  | a :: as =>
      if a.scored == 0 then
        fail s!"accuracy {a.tag}/{a.bench}: scored must be > 0"
      else if a.correct > a.scored then
        fail s!"accuracy {a.tag}/{a.bench}: correct {a.correct} > scored {a.scored}"
      else if a.milli > 1000 then
        fail s!"accuracy {a.tag}/{a.bench}: accuracy_milli {a.milli} > 1000"
      else
        let expected := (a.correct * 1000 + a.scored / 2) / a.scored
        if a.milli != expected then
          fail s!"accuracy {a.tag}/{a.bench}: accuracy_milli {a.milli} != expected {expected}"
        else
          checkAccuracyLines as

def checkToolLines : List ScoreLine → IO Unit
  | [] => pure ()
  | t :: ts =>
      if t.scored == 0 then
        fail s!"tool {t.tag}: scored must be > 0"
      else if t.correct > t.scored then
        fail s!"tool {t.tag}: correct {t.correct} > scored {t.scored}"
      else if t.milli > 1000 then
        fail s!"tool {t.tag}: accuracy_milli {t.milli} > 1000"
      else
        let expected := (t.correct * 1000 + t.scored / 2) / t.scored
        if t.milli != expected then
          fail s!"tool {t.tag}: accuracy_milli {t.milli} != expected {expected}"
        else
          checkToolLines ts

def checkSpeedSamples : List SpeedSamples → IO Unit
  | [] => pure ()
  | s :: ss =>
      if s.samples.isEmpty then
        fail s!"speed_samples {s.tag}: no samples"
      else if s.samples.any (fun x => x == 0) then
        fail s!"speed_samples {s.tag}: zero sample"
      else
        checkSpeedSamples ss

def findSamples (tag : String) : List SpeedSamples → Option (List Nat)
  | [] => none
  | s :: ss => if s.tag == tag then some s.samples else findSamples tag ss

def insertNat (v : Nat) : List Nat → List Nat
  | [] => [v]
  | y :: ys => if v <= y then v :: y :: ys else y :: insertNat v ys

def sortNat (xs : List Nat) : List Nat :=
  xs.foldl (fun acc x => insertNat x acc) []

def medianOf (xs : List Nat) : Option Nat :=
  let n := xs.length
  if n == 0 then
    none
  else if n % 2 == 1 then
    xs.get? (n / 2)
  else
    match xs.get? (n / 2 - 1), xs.get? (n / 2) with
    | some a, some b => some ((a + b) / 2)
    | _, _ => none

def checkSpeedMedians (samples : List SpeedSamples) : List (String × Nat) → IO Unit
  | [] => pure ()
  | (tag, milli) :: rest =>
      if milli == 0 then
        fail s!"speed_median {tag}: must be > 0"
      else
        match findSamples tag samples with
        | none => fail s!"speed_median {tag}: no matching speed_samples"
        | some xs =>
            match medianOf (sortNat xs) with
            | none => fail s!"speed_median {tag}: empty samples"
            | some med =>
                if med != milli then
                  fail s!"speed_median {tag}: {milli} != median {med}"
                else
                  checkSpeedMedians samples rest

def hasMedian (tag : String) : List (String × Nat) → Bool
  | [] => false
  | (t, _) :: rest => if t == tag then true else hasMedian tag rest

def checkSpeedMedianCoverage (medians : List (String × Nat)) : List SpeedSamples → IO Unit
  | [] => pure ()
  | s :: ss =>
      if !(hasMedian s.tag medians) then
        fail s!"speed_samples {s.tag}: no matching speed_median"
      else
        checkSpeedMedianCoverage medians ss

def checkVisions : List (String × Nat × Nat) → IO Unit
  | [] => pure ()
  | (tag, a, b) :: rest =>
      if a == 2 && b == 2 then
        checkVisions rest
      else if (a == 0 && b == 0) || (a == 1 && b == 1) then
        checkVisions rest
      else
        fail s!"vision {tag}: flags {a}/{b} must be equal measured (0/0 or 1/1) or unmeasured (2/2)"

def hasAccuracy (accs : List AccuracyLine) (tag bench : String) (milli : Nat) : Bool :=
  accs.any (fun a => a.tag == tag && a.bench == bench && a.milli == milli)

def checkReports (accs : List AccuracyLine) : List ReportLine → IO Unit
  | [] => pure ()
  | r :: rs =>
      if hasAccuracy accs r.tag r.bench r.milli then
        checkReports accs rs
      else
        fail s!"report_accuracy {r.tag}/{r.bench}: no matching accuracy with accuracy_milli {r.milli}"

def validate (st : FactsState) : IO Nat := do
  let n ← match st.meta with
    | some n => pure n
    | none => fail "missing meta models line"
  if st.models.isEmpty then
    fail "no model lines"
  if st.models.length != n then
    fail s!"model count mismatch: meta models {n} != {st.models.length} model lines"
  checkUniqueTags [] st.models
  checkAccuracyLines st.accuracies
  checkToolLines st.tools
  checkSpeedSamples st.speedSamples
  checkSpeedMedians st.speedSamples st.speedMedians
  checkSpeedMedianCoverage st.speedMedians st.speedSamples
  checkVisions st.visions
  checkReports st.accuracies st.reportAccuracies
  pure st.models.length

def main (args : List String) : IO UInt32 := do
  let path ← match args with
    | p :: _ => pure p
    | [] => fail "usage: BenchmarkInvariants.lean <facts_path>"
  let text ← IO.FS.readFile path
  let lines := (text.splitOn "\n").map (fun l => l.trim)
  let st ← parseLines lines {}
  let n ← validate st
  IO.println s!"LEAN_OK {n} models"
  pure 0
