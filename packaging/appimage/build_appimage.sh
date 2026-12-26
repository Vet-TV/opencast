#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VARIANT="${1:-thin}"   # thin | cuda
VERSION="${OPENCAST_VERSION:-0.1.0}"
ARCH="x86_64"
BUNDLE_CUDA_REDIST="${BUNDLE_CUDA_REDIST:-0}"

if [[ "$VARIANT" != "thin" && "$VARIANT" != "cuda" ]]; then
    echo "Usage: $0 [thin|cuda]" >&2
    exit 1
fi

APPIMAGETOOL="$ROOT_DIR/tools/appimagetool-x86_64.AppImage"
if [ ! -x "$APPIMAGETOOL" ]; then
    echo "ERROR: $APPIMAGETOOL not found. Run scripts/fetch_deps.sh first." >&2
    exit 1
fi

BUILD_DIR="$ROOT_DIR/build-${VARIANT}"
echo "[appimage] Building OpenCast (${VARIANT})..."
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DOPENCAST_VARIANT="$VARIANT" \
    -DOPENCAST_BUILD_TESTS=OFF
cmake --build "$BUILD_DIR" -j"$(nproc)"

APPDIR="$ROOT_DIR/dist/appimage/AppDir-${VARIANT}"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
         "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
         "$APPDIR/usr/share/metainfo" "$APPDIR/usr/share/opencast/scripts" \
         "$APPDIR/usr/share/doc/opencast"

cp "$BUILD_DIR/opencast" "$APPDIR/usr/bin/opencast"
chmod 755 "$APPDIR/usr/bin/opencast"

# Copy ONNX Runtime libraries (NEVER copy host libcuda/libGL/libGLX/libX11/libc)
if [ "$VARIANT" = "cuda" ]; then
    ORT_SRC="$ROOT_DIR/third_party/onnxruntime/lib-cuda"
    OUT_NAME="OpenCast-${VERSION}-cuda-${ARCH}.AppImage"
else
    ORT_SRC="$ROOT_DIR/third_party/onnxruntime/lib-cpu"
    OUT_NAME="OpenCast-${VERSION}-${ARCH}.AppImage"
fi
cp -a "$ORT_SRC"/libonnxruntime*.so* "$APPDIR/usr/lib/"

# Optional CUDA 12/cuDNN 9 redist libs supplied by CI or local env
if [ "$VARIANT" = "cuda" ] && [ "$BUNDLE_CUDA_REDIST" = "1" ] && [ -n "${CUDA_REDIST_DIR:-}" ] && [ -d "$CUDA_REDIST_DIR" ]; then
    echo "[appimage] Bundling CUDA redist libs from $CUDA_REDIST_DIR (excluding host driver libs)..."
    mkdir -p "$APPDIR/usr/lib/cuda"
    find "$CUDA_REDIST_DIR" -maxdepth 2 \( -name '*.so*' \) \
        ! -name 'libcuda.so*' ! -name 'libnvidia-*' ! -name 'libGL*.so*' \
        -exec cp -a {} "$APPDIR/usr/lib/cuda/" \;
fi

cp "$ROOT_DIR/packaging/appimage/AppRun" "$APPDIR/AppRun"
chmod 755 "$APPDIR/AppRun"

cp "$ROOT_DIR/data/io.github.opencast.OpenCast.desktop" "$APPDIR/io.github.opencast.OpenCast.desktop"
cp "$ROOT_DIR/data/io.github.opencast.OpenCast.desktop" "$APPDIR/usr/share/applications/"
cp "$ROOT_DIR/data/io.github.opencast.OpenCast.metainfo.xml" "$APPDIR/usr/share/metainfo/"
cp "$ROOT_DIR/data/icons/io.github.opencast.OpenCast.png" "$APPDIR/io.github.opencast.OpenCast.png"
cp "$ROOT_DIR/data/icons/io.github.opencast.OpenCast.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/"
cp "$ROOT_DIR/data/icons/io.github.opencast.OpenCast.svg" "$APPDIR/usr/share/icons/hicolor/scalable/apps/"
cp "$ROOT_DIR/data/scripts/setup_v4l2loopback.sh" "$APPDIR/usr/share/opencast/scripts/"
chmod 755 "$APPDIR/usr/share/opencast/scripts/setup_v4l2loopback.sh"
cp "$ROOT_DIR/scripts/stage_cuda_redist.py" "$APPDIR/usr/share/opencast/scripts/"
chmod 755 "$APPDIR/usr/share/opencast/scripts/stage_cuda_redist.py"
cp "$ROOT_DIR/LICENSE" "$ROOT_DIR/NOTICE" "$ROOT_DIR/THIRD_PARTY_NOTICES.md" "$APPDIR/usr/share/doc/opencast/"

# Safety check: verify no forbidden host driver library leaked into AppDir
if find "$APPDIR/usr/lib" -maxdepth 2 \( -name 'libcuda.so*' -o -name 'libGL.so*' -o -name 'libGLX.so*' -o -name 'libc.so*' \) | grep -q .; then
    echo "ERROR: Forbidden host driver library detected inside AppDir!" >&2
    exit 1
fi

OUT_PATH="$ROOT_DIR/dist/appimage/$OUT_NAME"
rm -f "$OUT_PATH"
ARCH="$ARCH" APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGETOOL" --no-appstream "$APPDIR" "$OUT_PATH"
chmod +x "$OUT_PATH"
rm -rf "$APPDIR"
ls -lh "$OUT_PATH"
