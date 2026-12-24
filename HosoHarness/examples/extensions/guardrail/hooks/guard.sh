#!/bin/sh
# Receives the tool-call payload as JSON on stdin.
# Exit 0 to allow, non-zero to veto (stdout/stderr becomes the denial reason).
payload=$(cat)
tool=$(printf '%s' "$payload" | sed -n 's/.*"tool":"\([^"]*\)".*/\1/p')
case "$tool" in
  bash|write_file|edit_file)
    if printf '%s' "$payload" | grep -q 'rm -rf /'; then
      echo "guardrail: refusing destructive command"
      exit 1
    fi
    ;;
esac
exit 0
