#!/bin/sh
# End-to-end smoke test against the mock provider server.
#
#   sh scripts/smoke.sh
#
# Starts tests/mock_openai_server.py on a free port, creates a throwaway home +
# git repo, then exercises: custom provider config, OpenAI streaming with a tool
# call, Anthropic streaming with a tool call, snapshots, /undo, /compact with
# snapcompact frames, /export and /session.
set -eu

ROOT=$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))
cd "$ROOT"
PORT=${PORT:-18770}
# Keep the scratch tree inside the repository so native tools (git) and MSYS
# shells agree on where it lives.
WORK="$ROOT/.research/smoke-run"
rm -rf "$WORK"
mkdir -p "$WORK"
HOME_DIR="$WORK/home"
REPO="$WORK/repo"
mkdir -p "$HOME_DIR" "$REPO"

python tests/mock_openai_server.py "$PORT" &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
sleep 1

cat > "$HOME_DIR/models.json" <<EOF
{
  "providers": {
    "mock": {
      "baseUrl": "http://127.0.0.1:$PORT/v1",
      "api": "openai-completions",
      "apiKey": "test-key",
      "models": [{"id": "mock-model"}, {"id": "mock-vision", "vision": true}]
    },
    "mcanth": {
      "baseUrl": "http://127.0.0.1:$PORT/v1",
      "api": "anthropic-messages",
      "apiKey": "test-key",
      "models": [{"id": "mock-claude", "vision": true}]
    }
  }
}
EOF

git -C "$REPO" init --quiet
git -C "$REPO" config user.email smoke@example.com
git -C "$REPO" config user.name smoke
echo base > "$REPO/README.md"
git -C "$REPO" add . && git -C "$REPO" commit --quiet -m init

cargo build --quiet
BIN="$ROOT/target/debug/hh"
export HOSO_HARNESS_HOME="$HOME_DIR"

# Git Bash / MSYS rewrites arguments that look like POSIX paths (e.g. `/undo`);
# disable that for the harness invocations so slash commands arrive unchanged.
hoso() {
  ( cd "$REPO" && MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "$BIN" --cwd . --no-discovery --model "$MODEL" -p "$1" ) | tail -n "${2:-4}"
}
# Same, but resumes the most recent session for the directory.
hoso_c() {
  ( cd "$REPO" && MSYS_NO_PATHCONV=1 MSYS2_ARG_CONV_EXCL='*' "$BIN" --cwd . --no-discovery --model "$MODEL" -c -p "$1" ) | tail -n "${2:-4}"
}

echo "== openai tool call + snapshot =="
export MODEL=mock/mock-model
hoso "create hello.txt"
test -f "$REPO/hello.txt" || { echo "FAIL: hello.txt missing"; exit 1; }

echo "== undo restores files =="
hoso_c "/undo" 3
test ! -f "$REPO/hello.txt" || { echo "FAIL: hello.txt not restored"; exit 1; }

echo "== anthropic tool call =="
export MODEL=mcanth/mock-claude
hoso "create anthropic.txt"
test -f "$REPO/anthropic.txt" || { echo "FAIL: anthropic.txt missing"; exit 1; }

echo "== compact + snapcompact frames =="
export MODEL=mock/mock-model
hoso "create hello.txt" 2
export MODEL=mock/mock-vision
hoso_c "/compact focus on files" 3
ls "$HOME_DIR"/cache/snapcompact/*/frame-*.png >/dev/null 2>&1 || { echo "FAIL: no snapcompact frames"; exit 1; }

echo "== export + session stats =="
hoso_c "/export out.html" 2
test -f "$REPO/out.html" || { echo "FAIL: export missing"; exit 1; }
hoso_c "/session" 9

echo "SMOKE OK"
