#!/bin/sh
# on_user_prompt: inspect the prompt before it is sent to the model.
# Exit 0 to continue; non-zero output is shown as a transcript notice.
payload=$(cat)
prompt=$(printf '%s' "$payload" | sed -n 's/.*"prompt":"\([^"]*\)".*/\1/p')
case "$prompt" in
  *"prod"*)
    echo "heads up: prompt mentions prod — double-check destructive steps"
    ;;
esac
exit 0
