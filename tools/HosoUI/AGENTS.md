# HosoUI

Wails3 desktop GUI: Go backend (`appservice.go`, `main.go`, `gpu.go`,
`updater.go`) and frontend in `frontend/`.

- The app drives the Python tools in `tools/HosoCompress/` and
  `tools/HosoBuild/`; keep those paths in sync.
- Run `go test ./...` in this folder after backend changes.
