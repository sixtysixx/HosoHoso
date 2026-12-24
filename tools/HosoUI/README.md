# HosoUI

Wails3 desktop app for GGUF compression and `.hosohoso` build, convert, serve,
and bench workflows (Go backend, vanilla-JS frontend).

Needs Go 1.27+, Wails3, Bun/Node, `uv`, and for native builds Visual Studio
2022+, CUDA, CMake, and Ninja.

```sh
cd tools/HosoUI/frontend && bun install
cd .. && wails3 dev                    # development
cd tools/HosoUI && wails3 build        # -> bin/hosotoolkit.exe
```

Tests: `go test ./...` in `tools/HosoUI`. Docs:
[GUI](../docs/compression/gui.md).
