---
name: pdf-tools
description: Extract text and tables from PDF files. Use when reading, converting, or inspecting PDFs.
version: 0.1.0
---

# PDF tools

Read `references/formats.md` before converting a document. Run scripts relative to this skill directory.

## Steps

1. Confirm the PDF path with the user or from `@` attachments.
2. Use `bash` to run the extraction script (see `scripts/extract.sh`).
3. Report findings as a short table of pages, headings and extracted tables.
