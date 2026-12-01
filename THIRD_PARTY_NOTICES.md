# Third-party notices

This repository includes source and prebuilt Linux/aarch64 components obtained from the following upstream projects. Third-party components remain subject to their respective licenses.

| Component | Upstream source | Included notices |
|---|---|---|
| LocateAnything C++ example and RKNN3 integration | [Rockchip RKNN3 Model Zoo](https://github.com/airockchip/rknn3-model-zoo) V1.2.0 | Root `LICENSE` (Apache License 2.0) |
| RKNN3 API headers and runtime | RKNN3 Model Zoo / RKNN3 SDK V1.2.0 | Root `LICENSE`; unmodified runtime binaries |
| Tokenizer library | RKNN3 Model Zoo tokenizer | `3rdparty/tokenizer/licenses/` |
| RGA | [Rockchip librga](https://github.com/airockchip/librga) | `3rdparty/librga/README.md` and `3rdparty/librga/COPYING` |
| TurboJPEG | [libjpeg-turbo](https://libjpeg-turbo.org/) | `3rdparty/jpeg_turbo/LICENSE.md` |
| stb image / stb image write | [nothings/stb](https://github.com/nothings/stb) | `3rdparty/stb_image/LICENSE.txt` |

The RKNN3 and RGA shared/static libraries are bundled without modification to make the Linux/aarch64 sample build reproducible. System-specific RKNN3 transfer proxy and RK1828 firmware are not bundled; install compatible V1.2.0 runtime components through the official Rockchip SDK channels.
