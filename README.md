# LocateAnything_RK1828

LocateAnything-3B C++ deployment for an **RK3588 Linux host with an RK1828 M.2 coprocessor**, based on Rockchip RKNN3 Model Zoo V1.2.0.

The demo supports open-vocabulary visual grounding, single-image inference, and persistent-model batch inference. A directory is processed sequentially after loading the Vision/LLM models, tokenizer, embedding table, and image-embedding buffer **only once**.

> Model files and test images are not included in this repository. See [model/README.md](model/README.md).

## Features

- RKNN3 V1.2.0 inference on RK1828 with an RK3588 host.
- One persistent model instance for an entire image directory.
- Single `.jpg`, `.jpeg`, or `.png` files, or non-recursive directory batches.
- Case-insensitive image extensions and deterministic filename ordering.
- Open-vocabulary prompts; separate multiple categories with `</c>`.
- Per-image state reset, image-buffer cleanup, result visualization, and batch summaries.
- Output-collision and unsafe input/output checks before model initialization.
- Continues after ordinary per-image failures; returns nonzero if any processed image fails.
- Minimal bundled Linux/aarch64 build/runtime dependencies.

LocateAnything generates labels and coordinates, not YOLO-style calibrated confidence scores.

## Requirements

- RK3588 host running Linux/aarch64.
- RK1828 M.2 coprocessor connected through PCIe.
- Compatible **RKNN3 Runtime, `rknn3_transfer_proxy`, and RK1828 firmware V1.2.0**.
- CMake 3.15+, Make, and GCC/G++ with C++11 support.

The bundled binary dependencies target Linux/aarch64. Check the coprocessor after installing or upgrading the system runtime:

```bash
systemctl status rknn3.service
sudo rknn-smi info
sudo rknn-smi -v
```

## Prepare models

Copy the six required RKNN3 V1.2.0 runtime files into `model/llm/` and `model/vision/`. The complete file list and layout are documented in [model/README.md](model/README.md).

The official export example is available in [RKNN3 Model Zoo](https://github.com/airockchip/rknn3-model-zoo), under `examples/LocateAnything/`. Use RK1828-exported models with eight cores.

## Build

```bash
git clone https://github.com/A7bert777/LocateAnything_RK1828.git
cd LocateAnything_RK1828
cmake -S . -B build -DTARGET_SOC=rk3588 -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

The executable is generated at `build/rknn_locate_anything_demo`. Its build RPATH and `run_demo.sh` prefer the RKNN3 libraries in this repository's `rknn_lib/`.

`TARGET_SOC=rk3588` identifies the **host**, not the inference coprocessor. Model installation is disabled by default; use `-DINSTALL_MODELS=ON` only when the local model files should also be copied by `cmake --install`.

## Run batch inference

Place local images in `inputimage/`, then run:

```bash
./run_demo.sh
```

The default input is `inputimage`, and results are written to `outputimage/`. Input and output images are intentionally excluded from Git.

Script interface:

```text
./run_demo.sh [image_file_or_directory] [prompt] [output_directory]
```

Example with multiple container categories:

```bash
./run_demo.sh inputimage \
  "Locate all the instances that matches the following description: beverage bottle</c>plastic bottle</c>milk carton</c>aluminum can</c>glass bottle." \
  outputimage_containers
```

Single-image invocation remains supported:

```bash
./run_demo.sh inputimage/example.png \
  "Locate all the instances that matches the following description: bottle."
```

Select another RKNN3 device when needed:

```bash
RKNN3_DEVICE_ID=<device_id> ./run_demo.sh
```

The default device is `0003:31:00.0`; Vision and LLM core masks default to `0xff`, and the Vision input is `448x448`.

## Batch behavior

- Only the current directory level is scanned; subdirectories are not traversed.
- Files are collected and sorted before inference, then processed sequentially with the same prompt.
- Outputs use `<output_directory>/<input_stem>_out.png`.
- Inputs such as `foo.jpg` and `foo.png` conflict because they map to the same output; the batch is rejected before model loading.
- Input and output directories must differ. Empty directories and directories without supported images are rejected before model loading.
- Generated text, timing data, and image buffers are reset for every image. Model resources are not reloaded between images.
- Ordinary read, inference, or visualization failures are logged and processing continues. If LLM KV-cache recovery also fails, the batch aborts because the session is no longer safe to reuse.
- No detected box/point is counted as `no_results`, not as an inference failure, and no visualization is written for that image.
- The final process status is nonzero if any processed image failed.

Models remain resident for the lifetime of the batch process and are released before the process exits. This is not a persistent background inference service.

## Repository layout

```text
.
├── CMakeLists.txt
├── src/                    # Inference, session reuse, batch loop, visualization
├── include/                # LocateAnything interfaces
├── utils/                  # Image, file, and timing helpers
├── 3rdparty/               # Minimal Linux/aarch64 dependencies
├── rknn_lib/               # RKNN3 runtime loaded by the demo
├── model/README.md         # Required local model layout; binaries excluded
├── inputimage/README.md    # Local image placement; images excluded
└── docs/VERIFICATION.md    # Release verification notes
```

## Verification

On-device tests covered one initialization with two sequential inferences, default directory mode, single-file compatibility, corrupt-JPEG recovery, output collisions, empty inputs, and unsafe input/output directories. See [docs/VERIFICATION.md](docs/VERIFICATION.md).

## License and third-party components

Project source is distributed with the upstream Apache License 2.0 text in [LICENSE](LICENSE). Third-party components retain their respective licenses and notices; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the license files under `3rdparty/`.
