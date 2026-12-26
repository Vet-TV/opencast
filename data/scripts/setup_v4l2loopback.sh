#!/usr/bin/env bash
set -euo pipefail

echo "=== OpenCast Virtual Camera (v4l2loopback) Host Setup ==="

if ! command -v sudo >/dev/null 2>&1; then
    SUDO=""
else
    SUDO="sudo"
fi

if command -v apt-get >/dev/null 2>&1; then
    echo "[setup] Detected Debian/Ubuntu/Linux Mint (apt)"
    $SUDO apt-get update

    KVER="$(uname -r)"
    # Prefer Ubuntu 26.04 / Linux Mint 27 pre-built Secure-Boot-signed v4l2loopback module on Kernel 7.0+
    if apt-cache show "linux-modules-v4l2loopback-${KVER}" >/dev/null 2>&1; then
        echo "[setup] Installing pre-built signed module: linux-modules-v4l2loopback-${KVER}"
        $SUDO apt-get install -y "linux-modules-v4l2loopback-${KVER}" v4l-utils
    elif apt-cache show linux-modules-v4l2loopback-generic >/dev/null 2>&1; then
        echo "[setup] Installing pre-built signed generic module: linux-modules-v4l2loopback-generic"
        $SUDO apt-get install -y linux-modules-v4l2loopback-generic v4l-utils
    else
        echo "[setup] Installing v4l2loopback-dkms and kernel headers for ${KVER}..."
        $SUDO apt-get install -y v4l2loopback-dkms v4l-utils
    fi

    # Ensure PipeWire/Pulse CLI helpers exist for virtual mic creation
    $SUDO apt-get install -y pipewire-bin pulseaudio-utils 2>/dev/null || \
        $SUDO apt-get install -y pulseaudio-utils 2>/dev/null || true
elif command -v dnf >/dev/null 2>&1; then
    echo "[setup] Detected Fedora/RHEL (dnf)"
    echo "[setup] Note: v4l2loopback requires RPM Fusion or akmod-v4l2loopback."
    $SUDO dnf install -y v4l-utils akmod-v4l2loopback || $SUDO dnf install -y v4l-utils v4l2loopback
elif command -v pacman >/dev/null 2>&1; then
    echo "[setup] Detected Arch Linux (pacman)"
    $SUDO pacman -S --needed v4l2loopback-dkms v4l-utils
elif command -v zypper >/dev/null 2>&1; then
    echo "[setup] Detected openSUSE (zypper)"
    $SUDO zypper install -y v4l2loopback-kmp-default v4l-utils
else
    echo "[setup] Unknown package manager — install v4l2loopback-dkms and v4l-utils for your distro." >&2
    exit 1
fi

echo "[setup] Writing /etc/modprobe.d/opencast-v4l2loopback.conf and /etc/modules-load.d/opencast-v4l2loopback.conf..."
echo 'options v4l2loopback devices=1 video_nr=10 card_label="OpenCast Camera" exclusive_caps=1 max_buffers=4' | \
    $SUDO tee /etc/modprobe.d/opencast-v4l2loopback.conf >/dev/null
echo 'v4l2loopback' | $SUDO tee /etc/modules-load.d/opencast-v4l2loopback.conf >/dev/null

echo "[setup] Loading v4l2loopback kernel module..."
$SUDO modprobe -r v4l2loopback 2>/dev/null || true
if ! $SUDO modprobe v4l2loopback devices=1 video_nr=10 card_label="OpenCast Camera" exclusive_caps=1 max_buffers=4; then
    echo "[setup] ERROR: Failed to load v4l2loopback kernel module." >&2
    if command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi "enabled"; then
        echo "[setup] Secure Boot appears ENABLED on this laptop." >&2
        echo "[setup]   • On Linux Mint 27 / Ubuntu 26.04, install the signed module: sudo apt install linux-modules-v4l2loopback-\$(uname -r)" >&2
        echo "[setup]   • Or enroll the DKMS MOK key (or temporarily disable Secure Boot in MSI BIOS)." >&2
    fi
    exit 1
fi

echo "[setup] Done! Verify /dev/video10 with: v4l2-ctl --list-devices"
