# OpenCast

OpenCast is a clean-room native **C++20** Linux AI audio and camera broadcast studio inspired by NVIDIA Broadcast and [`Hkshoonya/nvidia-broadcast-linux`](https://github.com/Hkshoonya/nvidia-broadcast-linux).

It eliminates fragile Python / PyGObject / GTK4 / GStreamer runtime coupling across Linux distributions by compiling into a single fast native binary with dynamic `dlopen` loading for **ONNX Runtime (CPU / CUDA / TensorRT)**, **PipeWire/PulseAudio**, **GLX/OpenGL**, and optional **NVIDIA Maxine** SDKs.

## Features

- **AI Microphone Noise Removal** — DeepFilterNet3 48 kHz streaming ONNX denoiser with echo-free 3-hop (30 ms) dry/wet delay alignment and attenuation limit control.
- **Virtual Microphone & Virtual Speakers** — Userspace PipeWire/PulseAudio virtual sink/source pairing (`module-null-sink` + `module-remap-source`) with `pw-loopback` fallback.
- **Voice FX DSP Chain** — Butterworth HPF, hysteresis noise gate, warmth shelf biquad, soft-knee compressor/limiter, input gain, and real-time RMS/peak dBFS metering.
- **AI Background Removal, Blur & Replacement** — Supports **IS-Net** (Apache-2.0), **BiRefNet** (MIT), and optional user-fetched **RobustVideoMatting** (GPL-3.0) with fast 3-pass separable box blur, alpha edge refinement, temporal smoothing, and green-screen removal.
- **Face Tracking & Studio Enhancements** — **YuNet** ONNX face detector driving smooth **Auto-Framing**, adaptive **Face Relighting**, low-light temporal denoising, skin smoothing, sharpening, vignette, and eye-region assist.
- **Virtual Camera Output (`v4l2loopback`)** — Native V4L2 MMAP capture (MJPEG/YUYV/RGB24) and YUYV virtual camera output compatible with Discord, Zoom, OBS, Chrome, and Firefox.
- **Built-in Synthetic Studio Test Camera** — Test effects and preview pipelines without a physical webcam.
- **Native Dark Studio UI + Headless Daemon** — Self-contained X11/GLX + Dear ImGui UI plus `--daemon`, `--doctor`, `--self-test`, `--list-devices`, and `--download-model` CLI modes.
- **SHA-256-Verified Model & CUDA Runtime Manager** — Works out-of-the-box on CPU in thin builds with one-click verified model and GPU runtime downloads, plus full CUDA bundle packaging.
- **BYO NVIDIA Maxine Hook** — Optional dynamic `dlopen` detection for locally installed NGC Maxine Linux SDKs (never redistributed).

## Package Formats (Dual Variants: `thin` & `cuda`)

| Format | Thin Package | CUDA Bundle | Notes |
| :--- | :--- | :--- | :--- |
| **AppImage** | `OpenCast-<ver>-x86_64.AppImage` | `OpenCast-<ver>-cuda-x86_64.AppImage` | Never bundles host `libcuda.so*` / `libGL.so*` |
| **DEB** | `opencast_<ver>-1_amd64.deb` | `opencast-cuda_<ver>-1_amd64.deb` | Recommends `v4l2loopback-dkms`, installs modprobe & systemd user unit |
| **RPM** | `opencast-<ver>-1.x86_64.rpm` | `opencast-cuda-<ver>-1.x86_64.rpm` | Spec supports `--without cuda` / `--with cuda` |
| **Flatpak** | `io.github.opencast.OpenCast.yml` | `io.github.opencast.OpenCast.cuda.yml` | Uses `org.freedesktop.Platform//24.08`, `--device=all` for `/dev/video*` |
| **Snap** | `core24` strict confinement | `core24` strict + CUDA 12 libs | Host still provides `v4l2loopback` kernel module |

## Linux Mint 27 / MSI Optimus Laptop

Installing on Linux Mint 27 ("Adrien", Ubuntu 26.04 / Kernel 7.0)? See **[`docs/LINUX_MINT_SETUP.md`](docs/LINUX_MINT_SETUP.md)** for pre-built CUDA `.deb`/`.AppImage` setup, Secure-Boot-signed `v4l2loopback`, and hybrid NVIDIA Optimus tips.

## Quick Start

```bash
# 1. Fetch vendored C++ dependencies, ONNX Runtime 1.24.4, and appimagetool
bash scripts/fetch_deps.sh --with-gpu

# 2. Configure and build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"

# 3. Run unit & real ONNX Runtime integration tests
ctest --test-dir build --output-on-failure

# 4. Run diagnostics, fetch starter AI models, or self-test
./build/opencast --doctor
./build/opencast --download-starter-models
./build/opencast --self-test

# 5. Launch the Studio UI (or headless daemon with --daemon)
./build/opencast

# 6. Build dual-variant packages
bash scripts/build_packages.sh --format appimage,deb --variant both
```

## Virtual Camera Setup (Host)

AppImage, Flatpak, and Snap cannot ship kernel modules. To enable `/dev/video10` (`OpenCast Camera`), run:

```bash
bash data/scripts/setup_v4l2loopback.sh
```

## License

OpenCast source code is licensed under **Apache-2.0** (compatible with GPL-3.0). See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
OpenCast is not affiliated with or endorsed by NVIDIA Corporation.
