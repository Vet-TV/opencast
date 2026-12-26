#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY="$ROOT_DIR/third_party"
TOOLS_DIR="$ROOT_DIR/tools"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/opencast-fetch.XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

fetch_url() {
    curl -fsSL --retry 5 --retry-delay 3 --retry-all-errors --connect-timeout 20 "$@"
}

WITH_GPU=0
FORCE=0
for arg in "$@"; do
    case "$arg" in
        --with-gpu) WITH_GPU=1 ;;
        --force) FORCE=1 ;;
        -h|--help)
            echo "Usage: $0 [--with-gpu] [--force]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 1
            ;;
    esac
done

mkdir -p "$THIRD_PARTY" "$TOOLS_DIR"

# Fetch verbatim Apache-2.0 license text if placeholder is present
if [ "$FORCE" -eq 1 ] || ! grep -q "Grant of Patent License" "$ROOT_DIR/LICENSE" 2>/dev/null || grep -q "Full standard Apache License 2.0 text" "$ROOT_DIR/LICENSE" 2>/dev/null; then
    echo "[fetch] Downloading verbatim Apache-2.0 LICENSE..."
    if fetch_url "https://raw.githubusercontent.com/spdx/license-list-data/main/text/Apache-2.0.txt" -o "$TMP_DIR/LICENSE.txt"; then
        cp "$TMP_DIR/LICENSE.txt" "$ROOT_DIR/LICENSE"
    else
        echo "[fetch] Warning: could not fetch SPDX Apache-2.0 text; keeping existing LICENSE"
    fi
fi

# 1. Dear ImGui v1.93.1
IMGUI_VER="v1.93.1"
if [ "$FORCE" -eq 1 ] || [ ! -f "$THIRD_PARTY/imgui/imgui.h" ] || [ ! -f "$THIRD_PARTY/imgui/backends/imgui_impl_opengl3_loader.h" ]; then
    echo "[fetch] Downloading Dear ImGui $IMGUI_VER..."
    fetch_url "https://github.com/ocornut/imgui/archive/refs/tags/${IMGUI_VER}.tar.gz" -o "$TMP_DIR/imgui.tar.gz"
    rm -rf "$THIRD_PARTY/imgui"
    mkdir -p "$THIRD_PARTY/imgui/backends"
    tar -xzf "$TMP_DIR/imgui.tar.gz" -C "$TMP_DIR"
    SRC="$TMP_DIR/imgui-${IMGUI_VER#v}"
    cp "$SRC"/imgui.h "$SRC"/imgui.cpp "$SRC"/imgui_draw.cpp \
       "$SRC"/imgui_tables.cpp "$SRC"/imgui_widgets.cpp \
       "$SRC"/imgui_internal.h "$SRC"/imconfig.h \
       "$SRC"/imstb_rectpack.h "$SRC"/imstb_textedit.h "$SRC"/imstb_truetype.h \
       "$SRC"/LICENSE.txt "$THIRD_PARTY/imgui/"
    cp "$SRC"/backends/imgui_impl_opengl3.h \
       "$SRC"/backends/imgui_impl_opengl3.cpp \
       "$SRC"/backends/imgui_impl_opengl3_loader.h \
       "$THIRD_PARTY/imgui/backends/"
    echo "[fetch] Dear ImGui ready."
else
    echo "[fetch] Dear ImGui already present."
fi

# 2. nlohmann/json v3.12.0
JSON_VER="v3.12.0"
if [ "$FORCE" -eq 1 ] || [ ! -f "$THIRD_PARTY/nlohmann/json.hpp" ]; then
    echo "[fetch] Downloading nlohmann/json $JSON_VER..."
    mkdir -p "$THIRD_PARTY/nlohmann"
    fetch_url "https://github.com/nlohmann/json/releases/download/${JSON_VER}/json.hpp" -o "$THIRD_PARTY/nlohmann/json.hpp"
    echo "[fetch] nlohmann/json ready."
else
    echo "[fetch] nlohmann/json already present."
fi

# 3. stb headers
mkdir -p "$THIRD_PARTY/stb"
for hdr in stb_image.h stb_image_write.h; do
    if [ "$FORCE" -eq 1 ] || [ ! -f "$THIRD_PARTY/stb/$hdr" ]; then
        echo "[fetch] Downloading stb/$hdr..."
        fetch_url "https://raw.githubusercontent.com/nothings/stb/master/$hdr" -o "$THIRD_PARTY/stb/$hdr"
    fi
done
echo "[fetch] stb headers ready."

# 4. ONNX Runtime v1.24.4 (CPU)
ORT_VER="1.24.4"
ORT_DIR="$THIRD_PARTY/onnxruntime"
if [ "$FORCE" -eq 1 ] || [ ! -f "$ORT_DIR/include/onnxruntime_cxx_api.h" ] || [ ! -e "$ORT_DIR/lib-cpu/libonnxruntime.so" ]; then
    echo "[fetch] Downloading ONNX Runtime CPU $ORT_VER..."
    fetch_url "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz" -o "$TMP_DIR/ort-cpu.tgz"
    tar -xzf "$TMP_DIR/ort-cpu.tgz" -C "$TMP_DIR"
    SRC="$TMP_DIR/onnxruntime-linux-x64-${ORT_VER}"
    rm -rf "$ORT_DIR/include" "$ORT_DIR/lib-cpu"
    mkdir -p "$ORT_DIR/include" "$ORT_DIR/lib-cpu"
    cp -a "$SRC/include/." "$ORT_DIR/include/"
    cp -a "$SRC/lib"/libonnxruntime.so* "$ORT_DIR/lib-cpu/"
    [ -f "$SRC/LICENSE" ] && cp "$SRC/LICENSE" "$ORT_DIR/LICENSE"
    echo "[fetch] ONNX Runtime CPU ready."
else
    echo "[fetch] ONNX Runtime CPU already present."
fi

# 5. ONNX Runtime v1.24.4 (GPU / CUDA)
if [ "$WITH_GPU" -eq 1 ]; then
    if [ "$FORCE" -eq 1 ] || [ ! -e "$ORT_DIR/lib-cuda/libonnxruntime.so" ]; then
        echo "[fetch] Downloading ONNX Runtime GPU $ORT_VER..."
        fetch_url "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-gpu-${ORT_VER}.tgz" -o "$TMP_DIR/ort-gpu.tgz"
        tar -xzf "$TMP_DIR/ort-gpu.tgz" -C "$TMP_DIR"
        SRC="$TMP_DIR/onnxruntime-linux-x64-gpu-${ORT_VER}"
        rm -rf "$ORT_DIR/lib-cuda"
        mkdir -p "$ORT_DIR/lib-cuda"
        cp -a "$SRC/lib"/libonnxruntime*.so* "$ORT_DIR/lib-cuda/"
        echo "[fetch] ONNX Runtime GPU ready."
    else
        echo "[fetch] ONNX Runtime GPU already present."
    fi
fi

# 6. appimagetool
APPIMAGETOOL="$TOOLS_DIR/appimagetool-x86_64.AppImage"
if [ "$FORCE" -eq 1 ] || [ ! -x "$APPIMAGETOOL" ]; then
    echo "[fetch] Downloading appimagetool-x86_64.AppImage..."
    fetch_url "https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage" -o "$APPIMAGETOOL"
    chmod +x "$APPIMAGETOOL"
    echo "[fetch] appimagetool ready."
else
    echo "[fetch] appimagetool already present."
fi

echo "[fetch] All requested dependencies fetched successfully."
ls -lh "$ORT_DIR/lib-cpu"
[ "$WITH_GPU" -eq 1 ] && ls -lh "$ORT_DIR/lib-cuda"
ls -lh "$APPIMAGETOOL"
