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

def optStr (j : Json) (k : String) : IO (Option String) := do
  match j.getObjVal? k with
  | .error _ => pure none
  | .ok v =>
    match v with
    | .null => pure none
    | .str s => pure (some s)
    | _ => fail s!"field '{k}' must be a string or null"

def optNonEmpty (j : Json) (k : String) : IO (Option String) := do
  match ← optStr j k with
  | none => pure none
  | some s =>
    if s.isEmpty then fail s!"field '{k}' must not be empty"
    else pure (some s)

def optBool (j : Json) (k : String) : IO (Option Bool) := do
  match j.getObjVal? k with
  | .error _ => pure none
  | .ok v =>
    match v.getBool? with
    | .ok b => pure (some b)
    | .error _ => fail s!"field '{k}' must be a bool"

def optNat (j : Json) (k : String) : IO (Option Nat) := do
  match j.getObjVal? k with
  | .error _ => pure none
  | .ok v =>
    match v.getNat? with
    | .ok n => pure (some n)
    | .error _ => fail s!"field '{k}' must be a natural number"

def checkStrList (j : Json) (k : String) : IO Unit := do
  match j.getObjVal? k with
  | .error _ => pure ()
  | .ok v =>
    match v.getArr? with
    | .error _ => fail s!"field '{k}' must be an array"
    | .ok arr =>
      for item in arr do
        match item.getStr? with
        | .ok s =>
          if s.isEmpty then fail s!"field '{k}' entries must not be empty"
        | .error _ => fail s!"field '{k}' entries must be strings"

def checkBoolMap (j : Json) (k : String) : IO Unit := do
  match j.getObjVal? k with
  | .error _ => pure ()
  | .ok v =>
    match v.getObj? with
    | .error _ => fail s!"field '{k}' must be an object"
    | .ok obj =>
      Lean.RBNode.forM (fun (_ : String) (val : Json) => do
        match val.getBool? with
        | .ok _ => pure ()
        | .error _ => fail s!"field '{k}' values must be bools") obj

def checkStrMap (j : Json) (k : String) : IO Unit := do
  match j.getObjVal? k with
  | .error _ => pure ()
  | .ok v =>
    match v.getObj? with
    | .error _ => fail s!"field '{k}' must be an object"
    | .ok obj =>
      Lean.RBNode.forM (fun (_ : String) (val : Json) => do
        match val.getStr? with
        | .ok s =>
          if s.isEmpty then fail s!"field '{k}' values must not be empty"
        | .error _ => fail s!"field '{k}' values must be strings") obj

def checkWebSearch (j : Json) : IO Unit := do
  match j.getObjVal? "web_search" with
  | .error _ => pure ()
  | .ok ws =>
    match ws.getObj? with
    | .error _ => fail "field 'web_search' must be an object"
    | .ok _ =>
      let providers ← match ws.getObjVal? "providers" with
        | .error _ => fail "missing field 'web_search.providers'"
        | .ok v =>
          match v.getArr? with
          | .ok arr => pure arr
          | .error _ => fail "field 'web_search.providers' must be an array"
      if providers.isEmpty then fail "web_search.providers must not be empty"
      for item in providers do
        match item.getStr? with
        | .ok s =>
          if s.isEmpty then fail "web_search.providers entries must not be empty"
        | .error _ => fail "web_search.providers entries must be strings"
      let tf ← getStr ws "tinyfish_key_env"
      if tf.isEmpty then fail "web_search.tinyfish_key_env must not be empty"
      let par ← getStr ws "parallel_key_env"
      if par.isEmpty then fail "web_search.parallel_key_env must not be empty"
      let mr ← getField ws "max_results"
      match mr.getNat? with
      | .ok n =>
        if n == 0 then fail "web_search.max_results must be > 0"
      | .error _ => fail "field 'web_search.max_results' must be a natural number"

def checkSettings (j : Json) : IO Unit := do
  match j.getObj? with
  | .error _ => fail "settings root must be an object"
  | .ok _ => pure ()
  let thinking ← match j.getObjVal? "thinking" with
    | .error _ => pure "off"
    | .ok v =>
      match v.getStr? with
      | .ok s => pure s
      | .error _ => fail "field 'thinking' must be a string"
  if !(["off", "minimal", "low", "medium", "high"].contains thinking) then
    fail s!"invalid thinking level '{thinking}'"
  match (← optNonEmpty j "theme") with
  | some _ => pure ()
  | none => pure ()
  match (← optNonEmpty j "slash_prefix") with
  | some _ => pure ()
  | none => pure ()
  match (← optNonEmpty j "leader_key") with
  | some _ => pure ()
  | none => pure ()
  for key in ["snapshots", "snapcompact", "auto_discovery", "show_banner"] do
    let _ ← optBool j key
    pure ()
  match (← optNat j "compact_threshold_percent") with
  | some n =>
    if n < 1 || n > 100 then fail s!"compact_threshold_percent {n} outside 1..100"
  | none => pure ()
  match (← optNat j "max_steps") with
  | some n =>
    if n < 1 || n > 1000 then fail s!"max_steps {n} outside 1..1000"
  | none => pure ()
  checkStrList j "scoped_models"
  checkStrList j "trusted_projects"
  checkStrMap j "keybinds"
  checkBoolMap j "extensions_enabled"
  checkBoolMap j "mcp_enabled"
  checkWebSearch j
  match (← optStr j "model") with
  | some s => if s.isEmpty then fail "field 'model' must not be empty"
  | none => pure ()
  match (← optStr j "share_url") with
  | some s => if s.isEmpty then fail "field 'share_url' must not be empty"
  | none => pure ()

def main (args : List String) : IO UInt32 := do
  let path ← match args with
    | p :: _ => pure p
    | [] => fail "usage: SettingsInvariants.lean <settings.json>"
  let text ← IO.FS.readFile path
  let root ← match Json.parse text with
    | .ok j => pure j
    | .error e => fail s!"invalid JSON: {e}"
  checkSettings root
  IO.println "LEAN_SETTINGS_OK"
  pure 0
