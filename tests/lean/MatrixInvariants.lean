import Lean

open Lean

structure ModelEntry where
  tag : String
  model : String
  backend : String
  alias : String
  maxContext : Nat
  kv : String
  vision : String
  sha256 : String
  sizeBytes : Nat
  sampleLimit : Nat
  maxTokens : Nat
  startupTimeout : Nat
  benchmarks : List String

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

def getArr (j : Json) (k : String) : IO (Array Json) := do
  let v ← getField j k
  match v.getArr? with
  | .ok a => pure a
  | .error _ => fail s!"field '{k}' must be an array"

def isHexChar (c : Char) : Bool :=
  ('0' ≤ c && c ≤ '9') || ('a' ≤ c && c ≤ 'f') || ('A' ≤ c && c ≤ 'F')

def checkSha256 (tag sha : String) : IO Unit := do
  if sha.toList.length != 64 then
    fail s!"model {tag}: sha256 must have 64 hex characters"
  if !sha.toList.all isHexChar then
    fail s!"model {tag}: sha256 contains non-hex characters"

def parseModel (j : Json) : IO ModelEntry := do
  let tag ← getStr j "tag"
  let model ← getStr j "model"
  let backend ← getStr j "backend"
  let alias ← getStr j "alias"
  let maxContext ← getNat j "max_context"
  let kv ← getStr j "kv"
  let vision ← getStr j "vision"
  let sha ← getStr j "sha256"
  let sizeBytes ← getNat j "size_bytes"
  let sampleLimit ← getNat j "sample_limit"
  let maxTokens ← getNat j "max_tokens"
  let startupTimeout ← getNat j "startup_timeout"
  let bj ← getArr j "benchmarks"
  let mut benches : List String := []
  for item in bj do
    match item.getStr? with
    | .ok s => benches := benches ++ [s]
    | .error _ => fail s!"model {tag}: benchmark names must be strings"
  pure {
    tag := tag, model := model, backend := backend, alias := alias,
    maxContext := maxContext, kv := kv, vision := vision, sha256 := sha,
    sizeBytes := sizeBytes, sampleLimit := sampleLimit, maxTokens := maxTokens,
    startupTimeout := startupTimeout, benchmarks := benches
  }

def validateModel (m : ModelEntry) : IO Unit := do
  if m.tag.isEmpty then fail "model tag must not be empty"
  if m.model.isEmpty then fail s!"model {m.tag}: model path must not be empty"
  if m.backend != "native" && m.backend != "gguf" then
    fail s!"model {m.tag}: invalid backend '{m.backend}'"
  if m.alias.isEmpty then fail s!"model {m.tag}: alias must not be empty"
  if m.maxContext == 0 then fail s!"model {m.tag}: max_context must be > 0"
  if m.kv.isEmpty then fail s!"model {m.tag}: kv must not be empty"
  if m.vision.isEmpty then fail s!"model {m.tag}: vision must not be empty"
  checkSha256 m.tag m.sha256
  if m.sizeBytes == 0 then fail s!"model {m.tag}: size_bytes must be > 0"
  if m.sampleLimit < 20 then fail s!"model {m.tag}: sample_limit must be >= 20"
  if m.maxTokens < 1024 then fail s!"model {m.tag}: max_tokens must be >= 1024"
  if m.startupTimeout < 900 then fail s!"model {m.tag}: startup_timeout must be >= 900"
  if m.benchmarks.isEmpty then fail s!"model {m.tag}: benchmarks must not be empty"
  let seen := m.benchmarks.foldl (fun acc b => if acc.contains b then acc else acc ++ [b]) []
  if seen.length != m.benchmarks.length then
    fail s!"model {m.tag}: duplicate benchmark name"

def checkUniqueTags (seen : List String) (models : List ModelEntry) : IO Unit := do
  match models with
  | [] => pure ()
  | m :: rest =>
    if seen.contains m.tag then
      fail s!"duplicate model tag: {m.tag}"
    else
      checkUniqueTags (seen ++ [m.tag]) rest

def main (args : List String) : IO UInt32 := do
  let path := match args with
    | p :: _ => p
    | [] => "data/benchmarks/model_matrix.json"
  let text ← IO.FS.readFile path
  let root ← match Json.parse text with
    | .ok j => pure j
    | .error e => fail s!"invalid JSON in {path}: {e}"
  let version ← getNat root "version"
  if version != 1 then fail s!"unsupported matrix version {version}"
  let hardware ← getField root "hardware"
  let gpu ← getStr hardware "gpu"
  if gpu.isEmpty then fail "hardware.gpu must not be empty"
  let ramGb ← getNat hardware "ram_gb"
  if ramGb == 0 then fail "hardware.ram_gb must be > 0"
  let os ← getStr hardware "os"
  if os.isEmpty then fail "hardware.os must not be empty"
  let arr ← getArr root "models"
  if arr.isEmpty then fail "matrix must contain at least one model"
  let mut models : List ModelEntry := []
  for item in arr do
    let m ← parseModel item
    validateModel m
    models := models ++ [m]
  checkUniqueTags [] models
  IO.println s!"LEAN_MATRIX_OK {models.length} models"
  pure 0
