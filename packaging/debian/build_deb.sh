#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-thin}"   # thin | cuda
VERSION="${OPENCAST_VERSION:-0.1.0}"
REV="${PACKAGE_REV:-1}"
ARCH="amd64"
BUNDLE_CUDA_REDIST="${BUNDLE_CUDA_REDIST:-0}"

if [[ "$VARIANT" != "thin" && "$VARIANT" != "cuda" ]]; then
    echo "Usage: $0 [thin|cuda]" >&2
    exit 1
fi

BUILD_DIR="$ROOT_DIR/build-${VARIANT}"
if [ ! -x "$BUILD_DIR/opencast" ]; then
    cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DOPENCAST_VARIANT="$VARIANT" \
        -DOPENCAST_BUILD_TESTS=OFF
    cmake --build "$BUILD_DIR" -j"$(nproc)"
fi

if [ "$VARIANT" = "cuda" ]; then
    PKG_NAME="opencast-cuda"
    CONFLICTS="opencast"
    ORT_SRC="$ROOT_DIR/third_party/onnxruntime/lib-cuda"
    DESC_EXTRA="Bundled with ONNX Runtime GPU (CUDA/TensorRT execution providers)."
else
    PKG_NAME="opencast"
    CONFLICTS="opencast-cuda"
    ORT_SRC="$ROOT_DIR/third_party/onnxruntime/lib-cpu"
    DESC_EXTRA="Thin CPU-ready package with built-in one-click CUDA runtime and model downloader."
fi

STAGE="$(mktemp -d "${TMPDIR:-/tmp}/opencast-deb.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
PKG_DIR="$STAGE/${PKG_NAME}_${VERSION}-${REV}_${ARCH}"
mkdir -p "$PKG_DIR/DEBIAN" \
         "$PKG_DIR/usr/bin" \
         "$PKG_DIR/usr/lib/opencast" \
         "$PKG_DIR/usr/lib/systemd/user" \
         "$PKG_DIR/usr/share/applications" \
         "$PKG_DIR/usr/share/metainfo" \
         "$PKG_DIR/usr/share/icons/hicolor/scalable/apps" \
         "$PKG_DIR/usr/share/icons/hicolor/256x256/apps" \
         "$PKG_DIR/usr/share/opencast/scripts" \
         "$PKG_DIR/usr/share/doc/${PKG_NAME}"

cat > "$PKG_DIR/DEBIAN/control" << CTRL
Package: ${PKG_NAME}
Version: ${VERSION}-${REV}
Section: video
Priority: optional
Architecture: ${ARCH}
Conflicts: ${CONFLICTS}
Maintainer: OpenCast Contributors <opencast@example.org>
Depends: libc6, libstdc++6, libgcc-s1, libssl3t64 | libssl3, libx11-6, libgl1, libglx0, libpulse0
Recommends: linux-modules-v4l2loopback-generic | v4l2loopback-dkms, v4l-utils, pipewire-bin | pulseaudio-utils, libturbojpeg0 | libturbojpeg
Homepage: https://github.com/Vet-TV/opencast
Description: OpenCast - Native AI Audio & Camera Broadcast Studio for Linux
 Real-time microphone/speaker noise suppression (DeepFilterNet3), virtual
 audio devices (PipeWire/PulseAudio), background blur/removal/replacement,
 YuNet auto-framing, adaptive face relighting, and v4l2loopback virtual camera.
 ${DESC_EXTRA}
CTRL

cp "$ROOT_DIR/packaging/debian/postinst" "$ROOT_DIR/packaging/debian/prerm" "$ROOT_DIR/packaging/debian/postrm" "$PKG_DIR/DEBIAN/"
chmod 755 "$PKG_DIR/DEBIAN/postinst" "$PKG_DIR/DEBIAN/prerm" "$PKG_DIR/DEBIAN/postrm"

cp "$BUILD_DIR/opencast" "$PKG_DIR/usr/lib/opencast/opencast"
chmod 755 "$PKG_DIR/usr/lib/opencast/opencast"
cp -a "$ORT_SRC"/libonnxruntime*.so* "$PKG_DIR/usr/lib/opencast/"

if [ "$VARIANT" = "cuda" ] && [ "$BUNDLE_CUDA_REDIST" = "1" ] && [ -n "${CUDA_REDIST_DIR:-}" ] && [ -d "$CUDA_REDIST_DIR" ]; then
    mkdir -p "$PKG_DIR/usr/lib/opencast/cuda"
    find "$CUDA_REDIST_DIR" -maxdepth 2 -name '*.so*' \
        ! -name 'libcuda.so*' ! -name 'libnvidia-*' ! -name 'libGL*.so*' \
        -exec cp -a {} "$PKG_DIR/usr/lib/opencast/cuda/" \;
fi

cat > "$PKG_DIR/usr/bin/opencast" << 'WRAP'
#!/usr/bin/env bash
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
EXTRA=""
for d in "$DATA_HOME/opencast/runtime/cuda/lib/cuda" "$DATA_HOME/opencast/runtime/cuda/lib" "/usr/lib/opencast/cuda" "/usr/lib/opencast"; do
    [ -d "$d" ] && EXTRA="${EXTRA:+$EXTRA:}$d"
done
export LD_LIBRARY_PATH="${EXTRA}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec /usr/lib/opencast/opencast "$@"
WRAP
chmod 755 "$PKG_DIR/usr/bin/opencast"

cat > "$PKG_DIR/usr/lib/systemd/user/opencast.service" << 'SVC'
[Unit]
Description=OpenCast AI Audio & Camera Studio Daemon
After=graphical-session.target pipewire.service

[Service]
Type=simple
ExecStart=/usr/bin/opencast --daemon
Restart=on-failure
RestartSec=3

[Install]
WantedBy=graphical-session.target
SVC

cp "$ROOT_DIR/data/io.github.opencast.OpenCast.desktop" "$PKG_DIR/usr/share/applications/"
cp "$ROOT_DIR/data/io.github.opencast.OpenCast.metainfo.xml" "$PKG_DIR/usr/share/metainfo/"
cp "$ROOT_DIR/data/icons/io.github.opencast.OpenCast.svg" "$PKG_DIR/usr/share/icons/hicolor/scalable/apps/"
cp "$ROOT_DIR/data/icons/io.github.opencast.OpenCast.png" "$PKG_DIR/usr/share/icons/hicolor/256x256/apps/"
cp "$ROOT_DIR/data/scripts/setup_v4l2loopback.sh" "$PKG_DIR/usr/share/opencast/scripts/"
chmod 755 "$PKG_DIR/usr/share/opencast/scripts/setup_v4l2loopback.sh"
cp "$ROOT_DIR/scripts/stage_cuda_redist.py" "$PKG_DIR/usr/share/opencast/scripts/"
chmod 755 "$PKG_DIR/usr/share/opencast/scripts/stage_cuda_redist.py"
cp "$ROOT_DIR/LICENSE" "$ROOT_DIR/NOTICE" "$ROOT_DIR/THIRD_PARTY_NOTICES.md" "$PKG_DIR/usr/share/doc/${PKG_NAME}/"

# Guard against host driver leakage
if find "$PKG_DIR/usr/lib" \( -name 'libcuda.so*' -o -name 'libGL.so*' -o -name 'libGLX.so*' -o -name 'libc.so*' \) | grep -q .; then
    echo "ERROR: Forbidden host driver library detected inside DEB staging dir!" >&2
    exit 1
fi

mkdir -p "$ROOT_DIR/dist/deb"
OUT_DEB="$ROOT_DIR/dist/deb/${PKG_NAME}_${VERSION}-${REV}_${ARCH}.deb"
dpkg-deb -Zxz -z3 --root-owner-group --build "$PKG_DIR" "$OUT_DEB"
ls -lh "$OUT_DEB"
