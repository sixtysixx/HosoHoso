#!/bin/sh
# on_agent_end: post a short notice when a turn finishes.
payload=$(cat)
printf 'turn complete: %s\n' "$payload" | head -c 200
echo
exit 0
