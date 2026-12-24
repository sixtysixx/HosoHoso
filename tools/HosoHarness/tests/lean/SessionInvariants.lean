import Lean

open Lean

structure EntryInfo where
  id : String
  parent : Option String
  kind : String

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

def getArr (j : Json) (k : String) : IO (Array Json) := do
  let v ← getField j k
  match v.getArr? with
  | .ok a => pure a
  | .error _ => fail s!"field '{k}' must be an array"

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
    if s.isEmpty then fail s!"field '{k}' must not be empty when present"
    else pure (some s)

def parseHeader (j : Json) : IO Unit := do
  let kind ← getStr j "type"
  if kind != "session" then fail s!"header type must be 'session', got '{kind}'"
  let version ← getNat j "version"
  if version != 3 then fail s!"session version must be 3, got {version}"
  let _ ← getNonEmptyStr j "id"
  let _ ← getNonEmptyStr j "cwd"
  let _ ← getNonEmptyStr j "timestamp"
  let _ ← optNonEmpty j "name"
  let _ ← optNonEmpty j "model"
  let _ ← optNonEmpty j "thinking"
  let _ ← optNonEmpty j "parent_session"
  pure ()

def checkContentBlock (j : Json) : IO Unit := do
  let kind ← getNonEmptyStr j "type"
  match kind with
  | "text" => let _ ← getStr j "text"; pure ()
  | "thinking" => let _ ← getStr j "thinking"; pure ()
  | "image" =>
      let _ ← getNonEmptyStr j "media_type"
      let _ ← getStr j "data"
      pure ()
  | "tool_use" =>
      let _ ← getNonEmptyStr j "id"
      let _ ← getNonEmptyStr j "name"
      let _ ← getField j "input"
      pure ()
  | "tool_result" =>
      let _ ← getNonEmptyStr j "tool_use_id"
      let _ ← getStr j "content"
      pure ()
  | _ => fail s!"unknown content block type '{kind}'"

def checkMessage (j : Json) : IO Unit := do
  let msg ← getField j "message"
  let role ← getNonEmptyStr msg "role"
  if role != "user" && role != "assistant" && role != "system" && role != "tool" then
    fail s!"invalid message role '{role}'"
  let content ← getArr msg "content"
  for item in content do
    checkContentBlock item

def parseEntry (j : Json) : IO EntryInfo := do
  let kind ← getNonEmptyStr j "type"
  let allowed := ["message", "model_change", "thinking_change", "session_name",
                  "compaction", "branch_summary", "custom", "label"]
  if !allowed.contains kind then
    fail s!"unknown entry type '{kind}'"
  let id ← getNonEmptyStr j "id"
  let timestamp ← getNonEmptyStr j "timestamp"
  let _ := timestamp
  let parent ← optNonEmpty j "parentId"
  match kind with
  | "message" => checkMessage j
  | "model_change" => let _ ← getNonEmptyStr j "model"; pure ()
  | "thinking_change" => let _ ← getNonEmptyStr j "thinking"; pure ()
  | "session_name" => let _ ← getNonEmptyStr j "name"; pure ()
  | "compaction" =>
      let _ ← getStr j "summary"
      let _ ← getNat j "tokens_before"
      let _ ← optStr j "first_kept_entry_id"
      pure ()
  | "branch_summary" => let _ ← getStr j "summary"; pure ()
  | "custom" => let _ ← getNonEmptyStr j "custom_type"; pure ()
  | "label" =>
      let _ ← getNonEmptyStr j "target_id"
      let _ ← getNonEmptyStr j "label"
      pure ()
  | _ => fail s!"unknown entry type '{kind}'"
  pure { id := id, parent := parent, kind := kind }

def checkUnique (seen : List String) : List EntryInfo → IO Unit
  | [] => pure ()
  | e :: rest =>
      if seen.contains e.id then fail s!"duplicate entry id '{e.id}'"
      else checkUnique (e.id :: seen) rest

partial def walkParents (entries : List EntryInfo) (seen : List String) (cur : String) : IO Unit := do
  if seen.contains cur then
    fail s!"parent cycle detected at '{cur}'"
  else
    match entries.find? (fun e => e.id == cur) with
    | none => fail s!"parent entry '{cur}' not found"
    | some e =>
      match e.parent with
      | none => pure ()
      | some p => walkParents entries (cur :: seen) p

def checkEntry (entries : List EntryInfo) (e : EntryInfo) : IO Unit := do
  match e.parent with
  | none => pure ()
  | some _ => walkParents entries [] e.id

def checkArgs (args : List String) : IO String :=
  match args with
  | p :: _ => pure p
  | [] => fail "usage: SessionInvariants.lean <session.jsonl>"

def main (args : List String) : IO UInt32 := do
  let path ← checkArgs args
  let text ← IO.FS.readFile path
  let lines := ((text.splitOn "\n").map (fun l => l.trim)).filter (fun l => !l.isEmpty)
  let headerLine ← match lines with
    | h :: _ => pure h
    | [] => fail "empty session file"
  let headerJson ← match Json.parse headerLine with
    | .ok j => pure j
    | .error e => fail s!"invalid JSON in header: {e}"
  parseHeader headerJson
  let mut entries : List EntryInfo := []
  for line in lines.drop 1 do
    let j ← match Json.parse line with
      | .ok v => pure v
      | .error e => fail s!"invalid JSON entry: {e}"
    let e ← parseEntry j
    entries := entries ++ [e]
  checkUnique [] entries
  for e in entries do
    checkEntry entries e
  IO.println s!"LEAN_SESSION_OK {entries.length} entries"
  pure 0
