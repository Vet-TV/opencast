#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== [1/4] Verifying AppImage artifacts ==="
for img in dist/appimage/OpenCast-0.1.0-x86_64.AppImage dist/appimage/OpenCast-0.1.0-cuda-x86_64.AppImage; do
    test -x "$img"
    echo "--- Testing $img ---"
    APPIMAGE_EXTRACT_AND_RUN=1 "$img" --version
    APPIMAGE_EXTRACT_AND_RUN=1 "$img" --doctor
    APPIMAGE_EXTRACT_AND_RUN=1 "$img" --self-test
done

echo "=== [2/4] Verifying DEB artifacts ==="
for deb in dist/deb/opencast_0.1.0-1_amd64.deb dist/deb/opencast-cuda_0.1.0-1_amd64.deb; do
    test -f "$deb"
    echo "--- Inspecting $deb ---"
    dpkg-deb -I "$deb"
    DEB_CONTENTS="$(dpkg-deb -c "$deb")"
    printf '%s\n' "$DEB_CONTENTS" | grep -E 'usr/bin/opencast|libonnxruntime\.so|opencast\.service|OpenCast\.desktop'
    printf '%s\n' "$DEB_CONTENTS" | grep -q 'usr/share/opencast/scripts/setup_v4l2loopback\.sh'
    printf '%s\n' "$DEB_CONTENTS" | grep -q 'usr/share/opencast/scripts/stage_cuda_redist\.py'
    if printf '%s\n' "$DEB_CONTENTS" | grep -E 'libcuda\.so|libGL\.so|libGLX\.so|libc\.so'; then
        echo "ERROR: Forbidden host driver library found in $deb!" >&2
        exit 1
    fi
done

echo "=== [3/4] Validating XML, desktop, SVG, YAML, and RPM spec syntax ==="
python3 - <<'PY'
import pathlib, xml.etree.ElementTree as ET, subprocess, sys

for xml_path in [
    "data/io.github.opencast.OpenCast.metainfo.xml",
    "data/icons/io.github.opencast.OpenCast.svg",
]:
    ET.parse(xml_path)
    print(f"XML OK: {xml_path}")

desktop = pathlib.Path("data/io.github.opencast.OpenCast.desktop").read_text()
for req in ("[Desktop Entry]", "Type=Application", "Name=OpenCast", "Exec=opencast", "Icon=io.github.opencast.OpenCast"):
    assert req in desktop, f"Missing {req} in desktop file"
print("Desktop entry OK")

spec = pathlib.Path("packaging/rpm/opencast.spec").read_text()
for sec in ("%prep", "%build", "%install", "%files", "%changelog", "bcond_with cuda"):
    assert sec in spec, f"Missing {sec} in RPM spec"
print("RPM spec OK")

for yml in [
    "packaging/flatpak/io.github.opencast.OpenCast.yml",
    "packaging/flatpak/io.github.opencast.OpenCast.cuda.yml",
    "packaging/snap/snapcraft.yaml",
    ".github/workflows/ci.yml",
    ".github/workflows/release-packages.yml",
]:
    text = pathlib.Path(yml).read_text()
    assert len(text.strip()) > 50, f"Empty YAML: {yml}"
    # Validate with PyYAML if installed
    try:
        import yaml
        yaml.safe_load(text)
    except ImportError:
        pass
    print(f"YAML OK: {yml}")
PY

echo "=== [4/4] Checking shell and Python script syntax ==="
bash -n scripts/fetch_deps.sh scripts/build_packages.sh \
    data/scripts/setup_v4l2loopback.sh \
    packaging/appimage/AppRun packaging/appimage/build_appimage.sh \
    packaging/debian/build_deb.sh packaging/debian/postinst packaging/debian/prerm packaging/debian/postrm \
    packaging/rpm/build_rpm.sh packaging/flatpak/build_flatpak.sh packaging/snap/build_snap.sh
python3 -m py_compile scripts/stage_cuda_redist.py
python3 scripts/stage_cuda_redist.py --self-test

echo "=== ALL PACKAGING CHECKS PASSED ==="
