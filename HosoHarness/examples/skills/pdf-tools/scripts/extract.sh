#!/bin/sh
# Usage: extract.sh <file.pdf> [first-page] [last-page]
# Requires pdftotext (poppler-utils).
set -eu
f="${1:?usage: extract.sh <file.pdf> [first] [last]}"
first="${2:-1}"
last="${3:-9999}"
pdftotext -f "$first" -l "$last" -layout "$f" -
