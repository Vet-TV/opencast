# Third-Party Notices

OpenCast uses or integrates with the following open-source libraries and AI models:

## Libraries (Vendored / Dynamically Loaded at Runtime)

| Component | Version | License | Source |
| :--- | :--- | :--- | :--- |
| Dear ImGui | v1.93.1 | MIT | https://github.com/ocornut/imgui |
| nlohmann/json | v3.12.0 | MIT | https://github.com/nlohmann/json |
| stb (`stb_image`, `stb_image_write`) | master | Public Domain / MIT | https://github.com/nothings/stb |
| ONNX Runtime (CPU / GPU) | v1.24.4 | MIT | https://github.com/microsoft/onnxruntime |
| OpenSSL (`libcrypto`) | system | Apache-2.0 | https://www.openssl.org/ |
| libpulse-simple | system (dlopen) | LGPL-2.1+ | https://www.freedesktop.org/wiki/Software/PulseAudio/ |
| libturbojpeg (optional) | system (dlopen) | BSD-3-Clause / IJG | https://libjpeg-turbo.org/ |
| appimagetool (build tool) | continuous | MIT | https://github.com/AppImage/appimagetool |

## AI Models (On-Demand SHA-256-Verified Downloads — NOT Bundled in Source)

| Model ID | Filename | License | Notes |
| :--- | :--- | :--- | :--- |
| `deepfilternet3` | `deepfilternet3_streaming.onnx` | MIT / Apache-2.0 | Streaming 48 kHz speech denoiser (`yuyun2000/SpeechDenoiser` torchDF export) |
| `yunet` | `face_detection_yunet_2023mar.onnx` | MIT | Real-time face detection & 5-point landmarks (`opencv/opencv_zoo`) |
| `isnet` | `isnet-general-use.onnx` | Apache-2.0 | General-purpose foreground segmentation (`danielgatis/rembg`) |
| `birefnet` | `BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx` | MIT | High-quality foreground matting (`danielgatis/rembg`) |
| `rvm_mobile` | `rvm_mobilenetv3_fp32.onnx` | GPL-3.0 | Optional user-fetched recurrent video matting (`PeterL1n/RobustVideoMatting`) |
| `rvm_resnet` | `rvm_resnet50_fp32.onnx` | GPL-3.0 | Optional user-fetched high-accuracy recurrent matting (`PeterL1n/RobustVideoMatting`) |

## Proprietary Optional SDKs (Never Redistributed)

- **NVIDIA Maxine Linux SDK (AFX / VFX / AR):** Users may optionally download Maxine from NVIDIA NGC and point OpenCast to their local directory (`maxine_sdk_dir`). OpenCast never bundles or redistributes Maxine binaries or models.
- **NVIDIA Driver (`libcuda.so.1`):** Always loaded from the host OS driver stack. Never bundled in any package format.
