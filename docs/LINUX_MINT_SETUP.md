# OpenCast Setup Guide for Linux Mint 27 ("Adrien") & MSI NVIDIA Optimus Laptops

This guide gets **OpenCast** running with hardware-accelerated CUDA inference, virtual microphone noise suppression, and a virtual webcam on **Linux Mint 27** (Ubuntu 26.04 LTS base, Linux Kernel 7.0, Cinnamon 6.8, PipeWire) — including **MSI laptops with hybrid Intel/AMD + NVIDIA Optimus graphics**.

---

## 1. Confirm Your NVIDIA Driver & Hybrid GPU Mode

Open a terminal and run:

```bash
nvidia-smi
```

- If `nvidia-smi` shows your GeForce RTX GPU, you are ready!
- If not, open **Menu → Administration → Driver Manager**, install the recommended proprietary NVIDIA driver (550 / 570+), and reboot.
- On **MSI Optimus laptops**, OpenCast sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` automatically so GPU `0` always maps to your NVIDIA card even when the desktop runs on integrated graphics.
- Its desktop shortcut also includes a right-click action: **"Launch with NVIDIA GPU (PRIME Offload)"** (or run from terminal with `__NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia opencast`).

---

## 2. Install OpenCast (Recommended: `.deb` CUDA Bundle)

Download from the latest release at <https://github.com/Vet-TV/opencast/releases/latest>:

### Option A — Full CUDA `.deb` Package (Recommended for Linux Mint 27)
Includes ONNX Runtime GPU **plus** self-contained CUDA 12 / cuDNN 9 libraries (no system CUDA toolkit install required):

```bash
sudo apt install ./opencast-cuda_0.1.0-1_amd64.deb
```

### Option B — Full CUDA AppImage (Portable, No Install)

```bash
chmod +x OpenCast-0.1.0-cuda-x86_64.AppImage
./OpenCast-0.1.0-cuda-x86_64.AppImage
```

*(Note: Thin CPU builds are also published as `opencast_0.1.0-1_amd64.deb` and `OpenCast-0.1.0-x86_64.AppImage`; you can upgrade them to CUDA later inside **Models & GPU** or with `opencast --install-cuda-runtime`.)*

---

## 3. Enable the Virtual Camera (`v4l2loopback`)

Linux Mint 27 ships **Linux Kernel 7.0**. Run OpenCast's setup helper once:

```bash
bash /usr/share/opencast/scripts/setup_v4l2loopback.sh
```

- On Mint 27 / Ubuntu 26.04, this automatically prefers Ubuntu's **pre-built Secure-Boot-signed** `linux-modules-v4l2loopback-$(uname -r)` (or `linux-modules-v4l2loopback-generic`) package so it works out of the box with Kernel 7.0 and Secure Boot.
- Older kernels fall back to `v4l2loopback-dkms`.
- If Secure Boot blocks loading a DKMS module, either install the signed `linux-modules-v4l2loopback-$(uname -r)` package, enroll the MOK key when prompted, or disable Secure Boot in MSI BIOS (`Delete` at boot → Security → Secure Boot).

Verify `/dev/video10` exists:

```bash
v4l2-ctl --list-devices
```

You should see **OpenCast Camera** listed under `/dev/video10`.

---

## 4. Download the Starter AI Models

Launch **OpenCast** from your menu (or run `opencast`). On first launch, click **"Download Starter Pack"** in the top banner — or pre-fetch them from the terminal:

```bash
opencast --download-starter-models
```

This downloads and SHA-256-verifies:
- **DeepFilterNet3** (48 kHz real-time speech noise suppression)
- **YuNet** (face & eye landmark tracking for Auto-Frame, Relighting, and Enhance)
- **IS-Net** (Apache-2.0 background blur / removal / replacement)

*(Optional higher-quality matting models `birefnet`, `rvm_mobile`, and `rvm_resnet` are available inside **Models & GPU**.)*

---

## 5. Run Diagnostics & Select Devices in Your Apps

Check everything end-to-end:

```bash
opencast --doctor
opencast --self-test
```

Then in **Discord, OBS Studio, Zoom, Teams, or Chrome/Firefox**:
- **Microphone:** select **`OpenCast Virtual Microphone`** (`opencast_mic`)
- **Camera:** select **`OpenCast Camera`** (`/dev/video10`)

*(On MSI laptops, note that PipeWire is active by default on Mint 27 — click **Start Virtual Microphone** in OpenCast's Microphone tab to publish `OpenCast Virtual Microphone`.)*

---

## Troubleshooting

| Symptom | Fix |
| :--- | :--- |
| `EP: CPU` on an RTX laptop | Verify `nvidia-smi` works and confirm you installed `opencast-cuda` (or click **Download CUDA Runtime** and restart OpenCast). |
| Virtual camera says `not loaded` | Run `bash /usr/share/opencast/scripts/setup_v4l2loopback.sh` and click **Refresh Devices**. |
| Built-in webcam opens at wrong FPS or fails | Try toggling **Resolution** (`1280 x 720`) / **FPS** (`30 FPS`) in the Camera tab, or close other apps holding `/dev/video0`. |
| Cinnamon Wayland session | OpenCast runs natively via XWayland / X11 with zero extra config; fresh Mint 27 installs default to X11. |
| Want headless background startup | `systemctl --user enable --now opencast.service` |
