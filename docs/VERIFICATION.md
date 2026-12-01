# Verification notes

Verification was performed on 2026-11-30 using an RK3588 Linux/aarch64 host and an RK1828 M.2 coprocessor. The RKNN3 API and coprocessor firmware were V1.2.0; `rknn-smi` reported the device as Online with Health OK.

## On-device inference

- A single-image run completed with exit status 0 and produced a 1920x1080 PNG containing the expected cardboard-box and can boxes.
- A two-image directory batch completed with exit status 0. Log counts verified one Vision initialization, one LLM initialization, two Vision inferences, two LLM inferences, and two saved visualizations.
- The two inputs were copies of the same image; their output files were byte-identical, providing an additional deterministic session-reuse check.
- Default no-argument directory mode and explicit single-file mode both completed successfully.
- A batch beginning with an intentionally corrupt JPEG reported that image as failed, continued to the following valid PNG, and saved the valid result. Its final observed shell status was 255, corresponding to the program's `-1` partial-failure return.

## Preflight and recovery checks

- Empty input directories and directories without supported images were rejected before tokenizer/model initialization.
- Two input names mapping to the same output stem were rejected before model initialization.
- Identical input and output directories were rejected before model initialization.
- The batch summary reports total, processed, succeeded, failed, visualization, and no-result counts.
- LLM KV-cache recovery failure is treated as a fatal session error and aborts the remaining batch rather than risking state contamination.

Raw local logs, model files, test inputs, and generated output images are intentionally not distributed with this repository.

## Code-only package verification

- The exact staged publication tree was exported without local models, test images, outputs, build products, or editor settings.
- A fresh CMake configuration, native aarch64 build, and `cmake --install` succeeded using only the staged files.
- The exported `model/` and `inputimage/` directories contained only their placement guides.
- The installed executable resolved `librknn3_api.so` from its adjacent installed `lib/` directory.
- The largest staged file was approximately 10.6 MB; no Git LFS objects are required for this code-only package.
