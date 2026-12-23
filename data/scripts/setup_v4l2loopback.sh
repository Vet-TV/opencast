#!/usr/bin/env bash
set -euo pipefail

echo "=== OpenCast Virtual Camera (v4l2loopback) Host Setup ==="

if ! command -v sudo >/dev/null 2>&1; then
    SUDO=""
else
    SUDO="sudo"
fi

if command -v apt-get >/dev/null 2>&1; then
    echo "[setup] Detected Debian/Ubuntu (apt)"
    $SUDO apt-get update
    $SUDO apt-get install -y v4l2loopback-dkms v4l-utils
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
$SUDO modprobe v4l2loopback devices=1 video_nr=10 card_label="OpenCast Camera" exclusive_caps=1 max_buffers=4
echo "[setup] Done! Check /dev/video10 with: v4l2-ctl --list-devices"
