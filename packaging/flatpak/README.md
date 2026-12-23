# OpenCast Flatpak Packaging

Two manifests are provided using `org.freedesktop.Platform//24.08`:

- `io.github.opencast.OpenCast.yml` — **thin** CPU-ready build with on-demand SHA-256-verified model & CUDA runtime downloads.
- `io.github.opencast.OpenCast.cuda.yml` — **cuda** bundle including `libonnxruntime_providers_cuda.so` and optional CUDA 12 / cuDNN 9 redist libraries placed in `third_party/cuda-redist/`.

## Sandbox Tradeoff: `--device=all`

Flatpak currently lacks a portal for writing to virtual V4L2 loopback cameras (`/dev/video10`). Direct camera capture and `v4l2loopback` output therefore require `--device=all`.

## Host Prerequisite (`v4l2loopback`)

Flatpak cannot install or load kernel modules. Before launching OpenCast inside Flatpak for virtual camera output, run on the host:

```bash
bash data/scripts/setup_v4l2loopback.sh
```
