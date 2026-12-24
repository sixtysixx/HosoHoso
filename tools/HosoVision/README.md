# HosoVision

CUDA vision encoder and its build target (`hosohoso-vision`).

- `vision.cpp` is added to the root build with
  `add_subdirectory(tools/HosoVision)` in `CMakeLists.txt`.
- Output binary: `bin/hosohoso-vision`.
- Server-side image and video handling lives in `server/engine/vision.py`.

Docs: [documents](../docs/configuration/documents.md),
[image sources](../docs/configuration/image-sources.md).
